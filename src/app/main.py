"""BugWise FastAPI application."""

from __future__ import annotations

import json
import base64
import hashlib
import hmac
import html
import logging
import os
import re
import secrets
import sqlite3
import time
from threading import Lock
from urllib.parse import urlencode, urlsplit
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import yaml
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_environment_file(path: Path) -> None:
    load_dotenv(dotenv_path=path, override=False)


_load_environment_file(PROJECT_ROOT / ".env")

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from src.app import auth_tokens, db
from src.app import email_otp
from src.app.jdt_adapter import JdtBugRequest, recommend_jdt
from src.app.jdt_registry import JdtDeveloperProfile, JdtRegistryError, load_default_jdt_registry
from src.app.pipeline import run_pipeline
from src.app.schemas import BugSubmission, JdtRelatedBugRequest, RecommendationFeedback
from src.bugsim.jdt_related import JdtRelatedIndexUnavailable, find_jdt_related_bugs
from src.bugsim.similarity import exclude_query_bug, find_similar
from src.scoring.engine import final_rank_jdt

CONFIG_PATH = PROJECT_ROOT / "config.yaml"
with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
    APP_CONFIG = yaml.safe_load(config_file) or {}
AUTH_CONFIG = APP_CONFIG.get("auth", {})
SESSION_COOKIE_NAME = str(AUTH_CONFIG.get("session_cookie_name", "devmatch_session"))
SESSION_LIFETIME_HOURS = int(AUTH_CONFIG.get("session_lifetime_hours", 8))
if SESSION_LIFETIME_HOURS < 1:
    raise ValueError("auth.session_lifetime_hours must be at least one.")
if not SESSION_COOKIE_NAME or any(char in SESSION_COOKIE_NAME for char in " ;,\r\n"):
    raise ValueError("auth.session_cookie_name is invalid.")
LOGIN_ACCOUNT_EMAIL = str(AUTH_CONFIG.get("login_account_email", "admin@example.com"))
SESSION_MAX_AGE = SESSION_LIFETIME_HOURS * 60 * 60
AUTH_CONFIGURATION_MESSAGE = (
    "Sign-in is temporarily unavailable. Please contact your workspace administrator."
)
PASSWORD_HASH_ITERATIONS = 600_000
LOGIN_ATTEMPT_WINDOW_SECONDS = 15 * 60
LOGIN_FAILURE_LIMIT = 5
OTP_LIFETIME_SECONDS = 8 * 60
OTP_RESEND_COOLDOWN_SECONDS = 60
OTP_RATE_WINDOW_SECONDS = 60 * 60
OTP_RATE_LIMIT = 10
OTP_MAX_ATTEMPTS = 5
RESET_SESSION_LIFETIME_SECONDS = 10 * 60
PASSWORD_MIN_LENGTH = 12
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
logger = logging.getLogger(__name__)
# Failed-attempt state is intentionally in memory; it resets when the process restarts.
_FAILED_LOGIN_ATTEMPTS: dict[str, list[float]] = {}
_LOGIN_LOCKOUTS: dict[str, float] = {}
_AUTH_SCHEMA_PATHS: set[Path] = set()
_AUTH_SCHEMA_LOCK = Lock()
PUBLIC_AUTH_API_PATHS = {
    "/api/auth/register",
    "/api/auth/send-verification-otp",
    "/api/auth/verify-email-otp",
    "/api/auth/verify-email-link",
    "/api/auth/forgot-password",
    "/api/auth/verify-reset-otp",
    "/api/auth/reset-password",
    "/api/auth/reset-password-link",
}
PUBLIC_AUTH_PATHS = {
    "/auth/google/login",
    "/auth/google/callback",
}
GOOGLE_AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_CALLBACK_PATH = "/auth/google/callback"
GOOGLE_FRONTEND_ORIGINS = {
    "http://127.0.0.1:5173",
    "http://localhost:5173",
}
GOOGLE_OAUTH_MAX_AGE_SECONDS = 10 * 60


def _session_signing_is_configured() -> bool:
    return bool(os.environ.get("DEVMATCH_SESSION_SECRET"))


def _auth_environment_is_configured() -> bool:
    return _session_signing_is_configured()


def _google_oauth_settings() -> tuple[str, str, str]:
    client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
    redirect_uri = os.environ.get("GOOGLE_REDIRECT_URI", "").strip()
    if not client_id or not client_secret or not redirect_uri:
        raise ValueError("Google Sign-In is not configured.")

    parsed = urlsplit(redirect_uri)
    if (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path != GOOGLE_CALLBACK_PATH
    ):
        raise ValueError("Google Sign-In callback configuration is invalid.")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    ):
        raise ValueError("Google Sign-In callback must use HTTPS outside localhost.")
    return client_id, client_secret, redirect_uri


def _public_application_base_url() -> str:
    value = os.environ.get("DEVMATCH_PUBLIC_BASE_URL", "").strip()
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ValueError("The canonical public application URL is invalid.") from error

    if (
        not value
        or not hostname
        or parsed.username
        or parsed.password
        or port == 0
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise ValueError("The canonical public application URL is invalid.")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and hostname.lower() in {"127.0.0.1", "localhost", "::1"}
    ):
        raise ValueError("The canonical public application URL must use HTTPS.")
    return f"{parsed.scheme}://{parsed.netloc}".rstrip("/")


def _google_frontend_origin(request: Request) -> str:
    referer = request.headers.get("referer", "")
    parsed = urlsplit(referer)
    origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else ""
    return origin if origin in GOOGLE_FRONTEND_ORIGINS else ""


def _google_login_redirect(origin: str, error: str) -> RedirectResponse:
    location = f"/login?{urlencode({'oauth_error': error})}"
    if origin:
        location = origin + location
    return RedirectResponse(location, status_code=303)


def _exchange_google_authorization_code(
    code: str,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
    code_verifier: str,
) -> str:
    response = requests.post(
        GOOGLE_TOKEN_ENDPOINT,
        data={
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
            "code_verifier": code_verifier,
        },
        timeout=10,
    )
    response.raise_for_status()
    token_response = response.json()
    id_token = token_response.get("id_token") if isinstance(token_response, dict) else None
    if not isinstance(id_token, str) or not id_token:
        raise ValueError("Google token response did not contain an ID token.")
    return id_token


def _verify_google_id_token(
    id_token: str,
    client_id: str,
    expected_nonce: str,
) -> dict[str, Any]:
    from google.auth.transport.requests import Request as GoogleAuthRequest
    from google.auth.exceptions import GoogleAuthError
    from google.oauth2 import id_token as google_id_token

    try:
        claims = google_id_token.verify_oauth2_token(
            id_token,
            GoogleAuthRequest(),
            audience=client_id,
        )
    except GoogleAuthError as error:
        raise ValueError("Google ID token verification failed.") from error
    if not isinstance(claims, dict):
        raise ValueError("Google ID token claims are invalid.")
    token_nonce = claims.get("nonce")
    if not isinstance(token_nonce, str) or not hmac.compare_digest(expected_nonce, token_nonce):
        raise ValueError("Google ID token nonce is invalid.")
    return claims


def _create_or_get_google_user(email: str, name: str) -> int:
    _ensure_auth_schema()
    configured_admin = email == LOGIN_ACCOUNT_EMAIL.strip().casefold()
    configured_admin_hash = os.environ.get("DEVMATCH_ADMIN_PASSWORD_HASH", "")
    password_hash = (
        configured_admin_hash
        if configured_admin and configured_admin_hash
        else _hash_password(secrets.token_urlsafe(48))
    )
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        account = connection.execute(
            "SELECT user_id FROM auth_users WHERE email = ?",
            (email,),
        ).fetchone()
        if account is None:
            cursor = connection.execute(
                "INSERT INTO auth_users "
                "(name, email, password_hash, is_verified, is_admin, created_at) "
                "VALUES (?, ?, ?, 1, ?, ?)",
                (
                    name[:120] or email,
                    email,
                    password_hash,
                    int(configured_admin),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            return int(cursor.lastrowid)

        user_id = int(account["user_id"])
        connection.execute(
            "UPDATE auth_users SET is_verified = 1 WHERE user_id = ?",
            (user_id,),
        )
        return user_id


def _ensure_auth_schema() -> None:
    path = Path(db.DB_PATH).resolve()
    if path in _AUTH_SCHEMA_PATHS:
        return
    with _AUTH_SCHEMA_LOCK:
        if path not in _AUTH_SCHEMA_PATHS:
            db.init_db(path)
            _AUTH_SCHEMA_PATHS.add(path)


def _normalize_email(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().casefold()
    if len(normalized) > 254 or not EMAIL_PATTERN.fullmatch(normalized):
        return None
    return normalized


def _password_validation_error(password: object) -> str | None:
    if not isinstance(password, str) or not PASSWORD_MIN_LENGTH <= len(password) <= 256:
        return "Use a password between 12 and 256 characters."
    categories = (
        any(character.islower() for character in password),
        any(character.isupper() for character in password),
        any(character.isdigit() for character in password),
        any(not character.isalnum() for character in password),
    )
    if sum(categories) < 3:
        return "Use at least three of these: lowercase, uppercase, number, and symbol."
    return None


def _otp_digest(email: str, purpose: str, code: str) -> str:
    secret = os.environ.get("DEVMATCH_SESSION_SECRET", "")
    value = f"{purpose}\0{email}\0{code}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), value, hashlib.sha256).hexdigest()


def _record_otp_request(connection, purpose: str, client_ip: str, now: int) -> None:
    row = connection.execute(
        "SELECT window_started_at, request_count FROM auth_otp_rate_limits "
        "WHERE purpose = ? AND client_ip = ?",
        (purpose, client_ip),
    ).fetchone()
    if row is None or now - int(row["window_started_at"]) >= OTP_RATE_WINDOW_SECONDS:
        connection.execute(
            "INSERT INTO auth_otp_rate_limits "
            "(purpose, client_ip, window_started_at, request_count) VALUES (?, ?, ?, 1) "
            "ON CONFLICT(purpose, client_ip) DO UPDATE SET "
            "window_started_at = excluded.window_started_at, request_count = 1",
            (purpose, client_ip, now),
        )
        return
    if int(row["request_count"]) >= OTP_RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Please wait before requesting another code.")
    connection.execute(
        "UPDATE auth_otp_rate_limits SET request_count = request_count + 1 "
        "WHERE purpose = ? AND client_ip = ?",
        (purpose, client_ip),
    )


async def _issue_otp(email: str, purpose: str, client_ip: str) -> None:
    _ensure_auth_schema()
    if not _session_signing_is_configured():
        logger.error("OTP unavailable because the signed session secret is missing.")
        raise HTTPException(status_code=503, detail=AUTH_CONFIGURATION_MESSAGE)
    if not email_otp.email_service_is_configured():
        logger.error(
            "Email OTP delivery is not configured; RESEND_API_KEY and sender settings are missing."
        )
        raise HTTPException(
            status_code=503,
            detail="Email verification is temporarily unavailable. Please try again later.",
        )

    now = int(time.time())
    code = f"{secrets.randbelow(1_000_000):06d}"
    digest = _otp_digest(email, purpose, code)
    with db.connect() as connection:
        existing = connection.execute(
            "SELECT last_sent_at FROM auth_otp_challenges WHERE email = ? AND purpose = ?",
            (email, purpose),
        ).fetchone()
        if existing and now - int(existing["last_sent_at"]) < OTP_RESEND_COOLDOWN_SECONDS:
            raise HTTPException(
                status_code=429,
                detail="Please wait before requesting another code.",
                headers={"Retry-After": str(OTP_RESEND_COOLDOWN_SECONDS - (now - int(existing["last_sent_at"])))},
            )
        _record_otp_request(connection, purpose, client_ip, now)
        connection.execute(
            "INSERT INTO auth_otp_challenges "
            "(email, purpose, otp_hash, created_at, expires_at, attempts, last_sent_at) "
            "VALUES (?, ?, ?, ?, ?, 0, ?) "
            "ON CONFLICT(email, purpose) DO UPDATE SET "
            "otp_hash = excluded.otp_hash, created_at = excluded.created_at, "
            "expires_at = excluded.expires_at, attempts = 0, last_sent_at = excluded.last_sent_at",
            (email, purpose, digest, now, now + OTP_LIFETIME_SECONDS, now),
        )
    try:
        await run_in_threadpool(email_otp.send_otp_email, email, code, purpose)
    except email_otp.EmailServiceNotConfigured:
        _invalidate_otp(email, purpose, digest)
        logger.error(
            "Email OTP delivery is not configured; verify the Resend environment configuration."
        )
        raise HTTPException(
            status_code=503,
            detail="Email verification is temporarily unavailable. Please try again later.",
        ) from None
    except email_otp.EmailDeliveryFailed as error:
        _invalidate_otp(email, purpose, digest)
        logger.error("Email OTP delivery failed (%s).", str(error))
        raise HTTPException(
            status_code=503,
            detail="We could not send your email code. Please try again later.",
        ) from None


async def _issue_auth_email_link(
    email: str,
    user_id: int,
    purpose: auth_tokens.AuthTokenPurpose,
    client_ip: str,
) -> None:
    if not email_otp.email_service_is_configured():
        raise email_otp.EmailServiceNotConfigured

    base_url = _public_application_base_url()
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        _record_otp_request(connection, purpose, client_ip, int(time.time()))
    token = auth_tokens.create_auth_token(user_id, purpose)
    if purpose == "email_verification":
        link = f"{base_url}/login#verify-email={token}"
        sender = email_otp.send_verification_link_email
    else:
        link = f"{base_url}/login#reset-password={token}"
        sender = email_otp.send_password_reset_link_email
    try:
        await run_in_threadpool(sender, email, link)
    except (email_otp.EmailServiceNotConfigured, email_otp.EmailDeliveryFailed):
        auth_tokens.invalidate_auth_token(token, purpose)
        raise


def _invalidate_otp(email: str, purpose: str, digest: str) -> None:
    with db.connect() as connection:
        connection.execute(
            "DELETE FROM auth_otp_challenges WHERE email = ? AND purpose = ? AND otp_hash = ?",
            (email, purpose, digest),
        )


def _check_otp(email: str, purpose: str, code: object) -> str:
    if not isinstance(code, str) or not re.fullmatch(r"\d{6}", code):
        return "invalid"
    now = int(time.time())
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT otp_hash, expires_at, attempts FROM auth_otp_challenges "
            "WHERE email = ? AND purpose = ?",
            (email, purpose),
        ).fetchone()
        if row is None:
            return "invalid"
        if int(row["expires_at"]) <= now:
            connection.execute(
                "DELETE FROM auth_otp_challenges WHERE email = ? AND purpose = ?",
                (email, purpose),
            )
            return "expired"
        if int(row["attempts"]) >= OTP_MAX_ATTEMPTS:
            connection.execute(
                "DELETE FROM auth_otp_challenges WHERE email = ? AND purpose = ?",
                (email, purpose),
            )
            return "limited"
        valid = hmac.compare_digest(str(row["otp_hash"]), _otp_digest(email, purpose, code))
        if not valid:
            attempts = int(row["attempts"]) + 1
            if attempts >= OTP_MAX_ATTEMPTS:
                connection.execute(
                    "DELETE FROM auth_otp_challenges WHERE email = ? AND purpose = ?",
                    (email, purpose),
                )
                return "limited"
            connection.execute(
                "UPDATE auth_otp_challenges SET attempts = ? WHERE email = ? AND purpose = ?",
                (attempts, email, purpose),
            )
            return "invalid"
        connection.execute(
            "DELETE FROM auth_otp_challenges WHERE email = ? AND purpose = ?",
            (email, purpose),
        )
        return "valid"


def _otp_error(result: str) -> HTTPException:
    if result == "expired":
        return HTTPException(status_code=410, detail="This code has expired. Request a new one.")
    if result == "limited":
        return HTTPException(status_code=429, detail="Too many incorrect codes. Request a new one.")
    return HTTPException(status_code=400, detail="That code is not valid. Check it and try again.")


async def _read_json_object(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _safe_next_path(value: str | None) -> str:
    if not value or not value.startswith("/") or value.startswith("//") or "\\" in value:
        return "/"
    if any(ord(character) < 32 for character in value):
        return "/"
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or not parsed.path.startswith("/") or parsed.path.startswith("//"):
        return "/"
    return value


def _is_public_static_asset(path: str) -> bool:
    if path.startswith(("/assets/", "/static/")):
        return True
    suffix = path.rpartition(".")[2].lower()
    return suffix in {
        "css", "js", "mjs", "svg", "png", "jpg", "jpeg", "gif", "webp", "ico",
        "woff", "woff2", "ttf", "otf", "map",
    }


def _is_json_route(path: str) -> bool:
    return (
        path == "/openapi.json"
        or path == "/api"
        or path.startswith("/api/")
        or path in {"/feedback", "/recommendations"}
        or path.startswith("/recommendations/")
    )


class AuthenticationMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "/")
        method = scope.get("method", "GET").upper()
        if (
            path == "/login"
            or path in PUBLIC_AUTH_API_PATHS
            or path in PUBLIC_AUTH_PATHS
            or _is_public_static_asset(path)
        ):
            await self.app(scope, receive, send)
            return

        authenticated = (
            _auth_environment_is_configured()
            and scope.get("session", {}).get("authenticated") is True
        )
        if authenticated:
            await self.app(scope, receive, send)
            return

        if _is_json_route(path):
            response = JSONResponse({"detail": "Not authenticated"}, status_code=401)
        else:
            query = scope.get("query_string", b"").decode("latin-1")
            requested_path = path + (f"?{query}" if query else "")
            safe_next = _safe_next_path(requested_path)
            response = RedirectResponse(
                f"/login?{urlencode({'next': safe_next})}",
                status_code=302,
            )
        await response(scope, receive, send)


class RequestAwareSessionMiddleware:
    """Apply Starlette's signed session cookie and add Secure off localhost."""

    def __init__(self, app):
        self.app = app
        self.fallback_secret = secrets.token_urlsafe(32)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        secret = os.environ.get("DEVMATCH_SESSION_SECRET") or self.fallback_secret
        session_middleware = SessionMiddleware(
            self.app,
            secret_key=secret,
            session_cookie=SESSION_COOKIE_NAME,
            max_age=SESSION_MAX_AGE,
            same_site="lax",
            https_only=False,
        )
        host_header = next(
            (value.decode("latin-1") for name, value in scope.get("headers", []) if name.lower() == b"host"),
            "",
        )
        hostname = (urlsplit(f"//{host_header}").hostname or "").lower()
        secure_cookie = hostname not in {"localhost", "127.0.0.1", "::1"} and not hostname.endswith(".localhost")
        cookie_prefix = f"{SESSION_COOKIE_NAME}=".encode("ascii").lower()

        async def send_with_security(message):
            if secure_cookie and message["type"] == "http.response.start":
                headers = []
                for name, value in message.get("headers", []):
                    if name.lower() == b"set-cookie" and value.lower().startswith(cookie_prefix):
                        if b"; secure" not in value.lower():
                            value += b"; Secure"
                    headers.append((name, value))
                message = {**message, "headers": headers}
            await send(message)

        await session_middleware(scope, receive, send_with_security)



@asynccontextmanager
async def lifespan(_app):
    db.init_db()
    _AUTH_SCHEMA_PATHS.add(Path(db.DB_PATH).resolve())

    admin_hash = os.environ.get("DEVMATCH_ADMIN_PASSWORD_HASH", "").strip()

    if admin_hash:
        admin_email = LOGIN_ACCOUNT_EMAIL.strip().casefold()

        with db.connect() as connection:
            connection.execute(
                """
                INSERT INTO auth_users
                (name, email, password_hash, is_verified, is_admin, created_at)
                VALUES (?, ?, ?, 1, 1, ?)
                ON CONFLICT(email) DO UPDATE SET
                    password_hash = excluded.password_hash,
                    is_verified = 1,
                    is_admin = 1
                """,
                (
                    "Workspace administrator",
                    admin_email,
                    admin_hash,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

        logger.info("Configured workspace administrator synchronized.")
    else:
        logger.warning(
            "DEVMATCH_ADMIN_PASSWORD_HASH is missing; "
            "the configured bootstrap admin cannot sign in."
        )

    if not _session_signing_is_configured():
        logger.error(
            "DEVMATCH_SESSION_SECRET is missing; "
            "sign-in and session creation are disabled."
        )

    if not email_otp.email_service_is_configured():
        logger.warning(
            "Email OTP delivery is unavailable. Configure RESEND_API_KEY "
            "and, if using a custom sender, RESEND_FROM_EMAIL."
        )

    yield


app = FastAPI(title="BugWise Developer Recommendation", version="1.0.0", lifespan=lifespan)
app.add_middleware(AuthenticationMiddleware)
app.add_middleware(RequestAwareSessionMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_credentials=True, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    if _auth_environment_is_configured() and request.session.get("authenticated") is True:
        return RedirectResponse(_safe_next_path(request.query_params.get("next")), status_code=303)
    return _login_html_response(
        next_path=_safe_next_path(request.query_params.get("next")),
        notice="" if _auth_environment_is_configured() else AUTH_CONFIGURATION_MESSAGE,
    )


def _login_html_response(
    *,
    next_path: str = "/",
    error: str = "",
    notice: str = "",
    status_code: int = 200,
) -> HTMLResponse:
    template_path = PROJECT_ROOT / "frontend" / "public" / "login.html"
    template = template_path.read_text(encoding="utf-8")
    return HTMLResponse(
        template.replace("{{AUTH_NOTICE}}", html.escape(notice))
        .replace("{{LOGIN_ERROR}}", html.escape(error))
        .replace("{{NEXT_PATH}}", html.escape(_safe_next_path(next_path), quote=True)),
        status_code=status_code,
    )


def _password_matches(password: str, encoded_hash: str) -> bool:
    try:
        algorithm, iteration_text, salt_text, expected_text = encoded_hash.split("$")
        iterations = int(iteration_text)
        salt = bytes.fromhex(salt_text)
        expected = bytes.fromhex(expected_text)
        if algorithm != "pbkdf2_sha256" or iterations < 200_000 or len(expected) != 32:
            return False
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_HASH_ITERATIONS)
    return f"pbkdf2_sha256${PASSWORD_HASH_ITERATIONS}${salt.hex()}${digest.hex()}"


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _prune_login_attempts(client_ip: str, now: float) -> None:
    failures = _FAILED_LOGIN_ATTEMPTS.get(client_ip, [])
    failures = [stamp for stamp in failures if now - stamp < LOGIN_ATTEMPT_WINDOW_SECONDS]
    if failures:
        _FAILED_LOGIN_ATTEMPTS[client_ip] = failures
    else:
        _FAILED_LOGIN_ATTEMPTS.pop(client_ip, None)


@app.post("/login")
async def login(request: Request):
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    form_submission = content_type == "application/x-www-form-urlencoded"
    if not _auth_environment_is_configured():
        if form_submission:
            return _login_html_response(
                next_path=request.query_params.get("next", "/"),
                notice=AUTH_CONFIGURATION_MESSAGE,
                status_code=503,
            )
        return JSONResponse({"detail": AUTH_CONFIGURATION_MESSAGE}, status_code=503)

    try:
        if content_type == "application/json":
            payload = await request.json()
        elif form_submission:
            from urllib.parse import parse_qs
            encoded = (await request.body()).decode("utf-8")
            payload = {key: values[-1] for key, values in parse_qs(encoded).items() if values}
        else:
            payload = {}
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        payload = {}

    if not isinstance(payload, dict):
        payload = {}
    email = _normalize_email(payload.get("email"))
    password = payload.get("password")
    if email is None or not isinstance(password, str) or not password:
        if form_submission:
            return _login_html_response(
                next_path=payload.get("next") or request.query_params.get("next", "/"),
                error="Email and password are required.",
                status_code=422,
            )
        return JSONResponse({"detail": "Email and password are required."}, status_code=422)

    client_ip = _client_ip(request)
    now = time.monotonic()
    lockout_until = _LOGIN_LOCKOUTS.get(client_ip)
    if lockout_until is not None:
        if now < lockout_until:
            if form_submission:
                return _login_html_response(
                    next_path=payload.get("next") or request.query_params.get("next", "/"),
                    error="Too many attempts. Try again later.",
                    status_code=429,
                )
            return JSONResponse({"detail": "Too many attempts. Try again later."}, status_code=429)
        _LOGIN_LOCKOUTS.pop(client_ip, None)

    email_matches = hmac.compare_digest(
        email.encode("utf-8"),
        LOGIN_ACCOUNT_EMAIL.strip().casefold().encode("utf-8"),
    )
    _ensure_auth_schema()
    with db.connect() as connection:
        account = connection.execute(
            "SELECT user_id, password_hash, is_verified FROM auth_users WHERE email = ?",
            (email,),
        ).fetchone()
    if account is not None:
        account_verified = bool(account["is_verified"])
        password_matches = _password_matches(password, str(account["password_hash"]))
        authenticated_user_id = int(account["user_id"]) if account_verified else None
    else:
        admin_hash = os.environ.get("DEVMATCH_ADMIN_PASSWORD_HASH", "")
        password_matches = bool(admin_hash) and _password_matches(password, admin_hash)
        account_verified = email_matches
        authenticated_user_id = None
    if not (account_verified and password_matches):
        _prune_login_attempts(client_ip, now)
        failures = _FAILED_LOGIN_ATTEMPTS.setdefault(client_ip, [])
        failures.append(now)
        if len(failures) >= LOGIN_FAILURE_LIMIT:
            _LOGIN_LOCKOUTS[client_ip] = now + LOGIN_ATTEMPT_WINDOW_SECONDS
        if form_submission:
            return _login_html_response(
                next_path=payload.get("next") or request.query_params.get("next", "/"),
                error="Email or password is incorrect.",
                status_code=401,
            )
        return JSONResponse({"detail": "Email or password is incorrect."}, status_code=401)

    request.session.clear()
    request.session.update({"authenticated": True, "email": email})
    if authenticated_user_id is not None:
        request.session["user_id"] = authenticated_user_id
    _FAILED_LOGIN_ATTEMPTS.pop(client_ip, None)
    _LOGIN_LOCKOUTS.pop(client_ip, None)
    next_path = _safe_next_path(payload.get("next") or request.query_params.get("next"))
    if form_submission:
        return RedirectResponse(next_path, status_code=303)
    return JSONResponse({"next": next_path})


@app.get("/auth/google/login")
async def google_login(request: Request):
    origin = _google_frontend_origin(request)
    if not _auth_environment_is_configured():
        logger.warning("Google Sign-In is unavailable because session signing is not configured.")
        return _google_login_redirect(origin, "unavailable")
    try:
        client_id, _, redirect_uri = _google_oauth_settings()
    except ValueError:
        logger.warning("Google Sign-In is unavailable because its server configuration is incomplete or invalid.")
        return _google_login_redirect(origin, "unavailable")

    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(48)
    code_challenge = base64.urlsafe_b64encode(
        hashlib.sha256(code_verifier.encode("ascii")).digest()
    ).rstrip(b"=").decode("ascii")
    request.session["google_oauth_state"] = state
    request.session["google_oauth_nonce"] = nonce
    request.session["google_oauth_code_verifier"] = code_verifier
    request.session["google_oauth_started_at"] = int(time.time())
    request.session["google_oauth_frontend_origin"] = origin
    request.session["google_oauth_next"] = _safe_next_path(request.query_params.get("next"))
    authorization_url = GOOGLE_AUTHORIZATION_ENDPOINT + "?" + urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "nonce": nonce,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    })
    return RedirectResponse(authorization_url, status_code=302)


@app.get(GOOGLE_CALLBACK_PATH)
async def google_oauth_callback(request: Request):
    expected_state = request.session.pop("google_oauth_state", "")
    nonce = request.session.pop("google_oauth_nonce", "")
    code_verifier = request.session.pop("google_oauth_code_verifier", "")
    started_at = request.session.pop("google_oauth_started_at", 0)
    origin = request.session.pop("google_oauth_frontend_origin", "")
    next_path = _safe_next_path(request.session.pop("google_oauth_next", "/"))
    returned_state = request.query_params.get("state", "")

    if (
        not isinstance(expected_state, str)
        or not expected_state
        or not isinstance(returned_state, str)
        or not hmac.compare_digest(expected_state, returned_state)
        or not isinstance(started_at, int)
        or not 0 <= int(time.time()) - started_at <= GOOGLE_OAUTH_MAX_AGE_SECONDS
        or not isinstance(nonce, str)
        or not nonce
        or not isinstance(code_verifier, str)
        or not code_verifier
    ):
        logger.warning("Google Sign-In callback rejected an invalid or expired state.")
        return _google_login_redirect(origin if isinstance(origin, str) else "", "failed")

    provider_error = request.query_params.get("error")
    if provider_error:
        return _google_login_redirect(
            origin if isinstance(origin, str) else "",
            "cancelled" if provider_error == "access_denied" else "failed",
        )

    code = request.query_params.get("code", "")
    if not code or len(code) > 4096:
        return _google_login_redirect(origin if isinstance(origin, str) else "", "failed")

    try:
        client_id, client_secret, redirect_uri = _google_oauth_settings()
        encoded_id_token = await run_in_threadpool(
            _exchange_google_authorization_code,
            code,
            client_id,
            client_secret,
            redirect_uri,
            code_verifier,
        )
        claims = await run_in_threadpool(_verify_google_id_token, encoded_id_token, client_id, nonce)
        issuer = claims.get("iss")
        audience = claims.get("aud")
        if issuer not in {"https://accounts.google.com", "accounts.google.com"}:
            raise ValueError("Google ID token issuer is invalid.")
        if isinstance(audience, list) and len(audience) > 1 and claims.get("azp") != client_id:
            raise ValueError("Google ID token authorized party is invalid.")
        if claims.get("email_verified") is not True:
            raise ValueError("Google account email is not verified.")
        email = _normalize_email(claims.get("email"))
        subject = claims.get("sub")
        if email is None or not isinstance(subject, str) or not subject:
            raise ValueError("Google ID token identity claims are invalid.")
        display_name = claims.get("name")
        if not isinstance(display_name, str) or not display_name.strip():
            display_name = email
        user_id = await run_in_threadpool(
            _create_or_get_google_user,
            email,
            display_name.strip(),
        )
    except (requests.RequestException, ValueError, KeyError, TypeError, sqlite3.Error):
        logger.warning("Google Sign-In callback could not authenticate the account.")
        return _google_login_redirect(origin if isinstance(origin, str) else "", "failed")

    request.session.clear()
    request.session.update({
        "authenticated": True,
        "email": email,
        "user_id": user_id,
    })
    destination = origin + next_path if origin else next_path
    return RedirectResponse(destination, status_code=303)


@app.post("/api/auth/register")
async def register_account(request: Request):
    payload = await _read_json_object(request)
    name = payload.get("name")
    email = _normalize_email(payload.get("email"))
    password = payload.get("password")
    confirmation = payload.get("confirm_password")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120:
        raise HTTPException(status_code=422, detail="Enter a name between 1 and 120 characters.")
    if email is None:
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    password_error = _password_validation_error(password)
    if password_error:
        raise HTTPException(status_code=422, detail=password_error)
    if not isinstance(confirmation, str) or not hmac.compare_digest(password, confirmation):
        raise HTTPException(status_code=422, detail="The passwords do not match.")
    if not _session_signing_is_configured():
        logger.error("Registration unavailable because DEVMATCH_SESSION_SECRET is missing.")
        raise HTTPException(status_code=503, detail=AUTH_CONFIGURATION_MESSAGE)

    _ensure_auth_schema()
    reserved_admin_email = LOGIN_ACCOUNT_EMAIL.strip().casefold()
    verification_user_id = None
    with db.connect() as connection:
        existing = connection.execute(
            "SELECT user_id, is_verified FROM auth_users WHERE email = ?",
            (email,),
        ).fetchone()
        if email != reserved_admin_email and (existing is None or not bool(existing["is_verified"])):
            if existing is None:
                password_hash = _hash_password(password)
                cursor = connection.execute(
                    "INSERT INTO auth_users (name, email, password_hash, is_verified, is_admin, created_at) "
                    "VALUES (?, ?, ?, 0, 0, ?)",
                    (name.strip(), email, password_hash, datetime.now(timezone.utc).isoformat()),
                )
                verification_user_id = int(cursor.lastrowid)
            else:
                verification_user_id = int(existing["user_id"])

    if verification_user_id is not None:
        try:
            await _issue_auth_email_link(
                email,
                verification_user_id,
                "email_verification",
                _client_ip(request),
            )
        except email_otp.EmailServiceNotConfigured:
            logger.warning("Verification-link email service is not configured.")
        except email_otp.EmailDeliveryFailed as error:
            logger.warning("Verification-link email delivery failed (%s).", str(error))
        except HTTPException as error:
            logger.warning("Verification-link request could not be completed (status=%s).", error.status_code)
        except ValueError:
            logger.error("DEVMATCH_PUBLIC_BASE_URL is missing or invalid.")
    return JSONResponse(
        {
            "detail": "If this address is eligible, a verification link may be sent.",
            "expires_in_seconds": auth_tokens.EMAIL_VERIFICATION_TOKEN_TTL_SECONDS,
            "resend_after_seconds": OTP_RESEND_COOLDOWN_SECONDS,
        },
        status_code=202,
    )


@app.post("/api/auth/send-verification-otp")
async def resend_verification_otp(request: Request):
    payload = await _read_json_object(request)
    email = _normalize_email(payload.get("email"))
    if email is None:
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if not _session_signing_is_configured():
        raise HTTPException(status_code=503, detail=AUTH_CONFIGURATION_MESSAGE)
    _ensure_auth_schema()
    with db.connect() as connection:
        account = connection.execute(
            "SELECT is_verified FROM auth_users WHERE email = ?",
            (email,),
        ).fetchone()
    if account is not None and not bool(account["is_verified"]):
        try:
            await _issue_otp(email, "email_verification", _client_ip(request))
        except HTTPException as error:
            if error.status_code == 503:
                logger.warning("Verification OTP could not be sent.")
    return JSONResponse(
        {
            "detail": "If this address has a pending registration, a code may be sent if email delivery is available.",
            "expires_in_seconds": OTP_LIFETIME_SECONDS,
            "resend_after_seconds": OTP_RESEND_COOLDOWN_SECONDS,
        },
        status_code=202,
    )


@app.post("/api/auth/verify-email-otp")
async def verify_email_otp(request: Request):
    payload = await _read_json_object(request)
    email = _normalize_email(payload.get("email"))
    if email is None:
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if not _session_signing_is_configured():
        raise HTTPException(status_code=503, detail=AUTH_CONFIGURATION_MESSAGE)
    _ensure_auth_schema()
    with db.connect() as connection:
        account = connection.execute(
            "SELECT user_id, is_verified FROM auth_users WHERE email = ?",
            (email,),
        ).fetchone()
    if account is None or bool(account["is_verified"]):
        raise _otp_error("invalid")
    result = _check_otp(email, "email_verification", payload.get("otp"))
    if result != "valid":
        raise _otp_error(result)
    with db.connect() as connection:
        connection.execute("UPDATE auth_users SET is_verified = 1 WHERE user_id = ?", (int(account["user_id"]),))
    return {"detail": "Email verified. You can now sign in."}


@app.post("/api/auth/forgot-password")
async def forgot_password(request: Request):
    payload = await _read_json_object(request)
    email = _normalize_email(payload.get("email"))
    if email is None:
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if not _session_signing_is_configured():
        logger.error("Password recovery unavailable because DEVMATCH_SESSION_SECRET is missing.")
        return JSONResponse(
            {"detail": "If an account exists, a password-reset link may be sent."},
            status_code=202,
        )

    _ensure_auth_schema()
    reset_user_id = None
    with db.connect() as connection:
        account = connection.execute(
            "SELECT user_id, is_verified FROM auth_users WHERE email = ?",
            (email,),
        ).fetchone()
        admin_hash = os.environ.get("DEVMATCH_ADMIN_PASSWORD_HASH", "")
        if (
            account is None
            and email == LOGIN_ACCOUNT_EMAIL.strip().casefold()
            and admin_hash
        ):
            connection.execute(
                "INSERT INTO auth_users "
                "(name, email, password_hash, is_verified, is_admin, created_at) "
                "VALUES (?, ?, ?, 1, 1, ?)",
                ("Workspace administrator", email, admin_hash, datetime.now(timezone.utc).isoformat()),
            )
            account = connection.execute(
                "SELECT user_id, is_verified FROM auth_users WHERE email = ?",
                (email,),
            ).fetchone()
        eligible = account is not None and bool(account["is_verified"])
        if eligible:
            reset_user_id = int(account["user_id"])

    if reset_user_id is not None:
        try:
            await _issue_auth_email_link(
                email,
                reset_user_id,
                "password_reset",
                _client_ip(request),
            )
        except email_otp.EmailServiceNotConfigured:
            logger.warning("Password-reset email service is not configured.")
        except email_otp.EmailDeliveryFailed as error:
            logger.warning("Password-reset email delivery failed (%s).", str(error))
        except HTTPException as error:
            logger.warning("Password-reset request could not be completed (status=%s).", error.status_code)
        except ValueError:
            logger.error("DEVMATCH_PUBLIC_BASE_URL is missing or invalid.")
    return JSONResponse(
        {
            "detail": "If an account exists, a password-reset link may be sent.",
            "expires_in_seconds": auth_tokens.PASSWORD_RESET_TOKEN_TTL_SECONDS,
            "resend_after_seconds": OTP_RESEND_COOLDOWN_SECONDS,
        },
        status_code=202,
    )


@app.post("/api/auth/verify-email-link")
async def verify_email_link(request: Request):
    payload = await _read_json_object(request)
    if not _session_signing_is_configured():
        raise HTTPException(status_code=503, detail=AUTH_CONFIGURATION_MESSAGE)
    _ensure_auth_schema()
    try:
        with db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            user_id = auth_tokens.consume_auth_token_in_transaction(
                connection,
                payload.get("token"),
                "email_verification",
            )
            cursor = connection.execute(
                "UPDATE auth_users SET is_verified = 1 WHERE user_id = ?",
                (user_id,),
            )
            if cursor.rowcount != 1:
                raise HTTPException(
                    status_code=400,
                    detail="This verification link is invalid or has expired.",
                )
    except auth_tokens.InvalidAuthToken as error:
        raise HTTPException(
            status_code=400,
            detail="This verification link is invalid or has expired.",
        ) from error

    return {"detail": "Email verified. You can now sign in."}


@app.post("/api/auth/verify-reset-otp")
async def verify_reset_otp(request: Request):
    payload = await _read_json_object(request)
    email = _normalize_email(payload.get("email"))
    if email is None:
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if not _session_signing_is_configured():
        raise HTTPException(status_code=503, detail=AUTH_CONFIGURATION_MESSAGE)
    _ensure_auth_schema()
    with db.connect() as connection:
        account = connection.execute(
            "SELECT user_id, is_verified FROM auth_users WHERE email = ?",
            (email,),
        ).fetchone()
    if account is None or not bool(account["is_verified"]):
        raise _otp_error("invalid")
    result = _check_otp(email, "password_reset", payload.get("otp"))
    if result != "valid":
        raise _otp_error(result)
    request.session.clear()
    request.session.update({
        "password_reset_user_id": int(account["user_id"]),
        "password_reset_expires_at": int(time.time()) + RESET_SESSION_LIFETIME_SECONDS,
    })
    return {"detail": "Code verified. Create a new password."}


@app.post("/api/auth/reset-password")
async def reset_password(request: Request):
    payload = await _read_json_object(request)
    password = payload.get("password")
    confirmation = payload.get("confirm_password")
    password_error = _password_validation_error(password)
    if password_error:
        raise HTTPException(status_code=422, detail=password_error)
    if not isinstance(confirmation, str) or not hmac.compare_digest(password, confirmation):
        raise HTTPException(status_code=422, detail="The passwords do not match.")
    user_id = request.session.get("password_reset_user_id")
    reset_expires_at = request.session.get("password_reset_expires_at")
    if (
        not isinstance(user_id, int)
        or not isinstance(reset_expires_at, int)
        or reset_expires_at <= int(time.time())
    ):
        request.session.clear()
        raise HTTPException(status_code=401, detail="Your password reset session has expired. Request a new code.")
    _ensure_auth_schema()
    new_hash = _hash_password(password)
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        account = connection.execute(
            "SELECT email FROM auth_users WHERE user_id = ? AND is_verified = 1",
            (user_id,),
        ).fetchone()
        if account is None:
            request.session.clear()
            raise HTTPException(status_code=401, detail="Your password reset session has expired. Request a new code.")
        connection.execute(
            "UPDATE auth_users SET password_hash = ? WHERE user_id = ?",
            (new_hash, user_id),
        )
        auth_tokens.invalidate_auth_tokens_in_transaction(
            connection,
            user_id,
            "password_reset",
        )
        connection.execute("DELETE FROM auth_otp_challenges WHERE email = ?", (str(account["email"]),))
    request.session.clear()
    return {"detail": "Your password was reset. You can now sign in."}


@app.post("/api/auth/reset-password-link")
async def reset_password_link(request: Request):
    payload = await _read_json_object(request)
    password = payload.get("password")
    confirmation = payload.get("confirm_password")
    password_error = _password_validation_error(password)
    if password_error:
        raise HTTPException(status_code=422, detail=password_error)
    if not isinstance(confirmation, str) or not hmac.compare_digest(password, confirmation):
        raise HTTPException(status_code=422, detail="The passwords do not match.")
    if not _session_signing_is_configured():
        raise HTTPException(status_code=503, detail=AUTH_CONFIGURATION_MESSAGE)

    _ensure_auth_schema()
    try:
        new_hash = _hash_password(password)
        with db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            user_id = auth_tokens.consume_auth_token_in_transaction(
                connection,
                payload.get("token"),
                "password_reset",
            )
            account = connection.execute(
                "SELECT email FROM auth_users WHERE user_id = ? AND is_verified = 1",
                (user_id,),
            ).fetchone()
            if account is None:
                raise HTTPException(
                    status_code=400,
                    detail="This password-reset link is invalid or has expired.",
                )
            connection.execute(
                "UPDATE auth_users SET password_hash = ? WHERE user_id = ?",
                (new_hash, user_id),
            )
            auth_tokens.invalidate_auth_tokens_in_transaction(
                connection,
                user_id,
                "password_reset",
            )
            connection.execute(
                "DELETE FROM auth_otp_challenges "
                "WHERE email = ? AND purpose = 'password_reset'",
                (str(account["email"]),),
            )
    except auth_tokens.InvalidAuthToken as error:
        raise HTTPException(
            status_code=400,
            detail="This password-reset link is invalid or has expired.",
        ) from error

    return {"detail": "Your password was reset. You can now sign in."}


@app.post("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


def _jdt_registry_or_503():
    """Load only the verified Member 2 JDT roster and train-history profiles."""
    try:
        return load_default_jdt_registry()
    except (FileNotFoundError, JdtRegistryError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def _jdt_profile_payload(profile: JdtDeveloperProfile) -> dict[str, Any]:
    return {
        "developer_id": profile.developer_id,
        "verified_assignment_count": profile.verified_assignment_count,
        "component_assignment_counts": dict(profile.component_assignment_counts),
        "first_assignment_time": profile.first_assignment_time,
        "last_assignment_time": profile.last_assignment_time,
    }


def _jdt_request_fingerprint(request: JdtBugRequest, top_k: int) -> str:
    canonical = json.dumps(
        {"request": request.model_dump(), "top_k": top_k},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _existing_jdt_idempotency(connection, idempotency_key: str) -> tuple[int, str] | None:
    """Find a JDT submission by its persisted retry key without developer joins."""
    rows = connection.execute(
        "SELECT bug_id, explanation_json FROM recommendations "
        "WHERE product = 'JDT' AND bug_id IS NOT NULL ORDER BY rec_id"
    ).fetchall()
    for row in rows:
        try:
            explanation = json.loads(row["explanation_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        metadata = explanation.get("_persistence", {})
        if metadata.get("idempotency_key") == idempotency_key:
            return int(row["bug_id"]), str(metadata.get("request_fingerprint", ""))
    return None


def _read_jdt_submission(connection, bug_id: int) -> dict[str, Any] | None:
    bug_row = connection.execute(
        "SELECT * FROM bugs WHERE bug_id = ? AND product = 'JDT'", (bug_id,)
    ).fetchone()
    if bug_row is None:
        return None
    recommendation_rows = connection.execute(
        "SELECT * FROM recommendations WHERE bug_id = ? AND product = 'JDT' ORDER BY rank",
        (bug_id,),
    ).fetchall()
    recommendations = []
    score_types = None
    recommendation_source = "member2_jdt_phase4"
    candidate_count = 79
    similar_bugs = []
    for row in recommendation_rows:
        item = dict(row)
        explanation = json.loads(item.pop("explanation_json"))
        item.update(explanation)
        score_types = item.get("score_types", score_types)
        recommendation_source = item.get("recommendation_source", recommendation_source)
        candidate_count = item.get("candidate_count", candidate_count)
        similar_bugs = item.get("similar_bugs", similar_bugs)
        recommendations.append(item)
    bug = dict(bug_row)
    return {
        "bug": bug,
        "created_at": bug["created_at"],
        "prediction_timestamp": bug["created_at"],
        "recommendation_source": recommendation_source,
        "candidate_count": candidate_count,
        "recommendations": recommendations,
        "similar_bugs": similar_bugs,
        "score_types": score_types or {
            "final_score": "ordinal rank utility; not probability or model confidence",
            "ml_score": "uncalibrated Phase 4 LinearSVC decision margin",
            "confidence": "heuristic evidence support; uncalibrated",
        },
    }


@app.post("/api/jdt/bugs")
def submit_jdt_bug(request: JdtBugRequest,
                   top_k: int = Query(5, ge=1, le=79),
                   idempotency_key: str | None = Header(
                       default=None, alias="Idempotency-Key", min_length=1, max_length=200
                   )):
    """Recommend JDT developers from Member 2, then apply Member 3 JDT scoring."""
    try:
        # Fetch and validate the complete roster from Member 2 before the JDT
        # scorer computes ordinal utilities and applies the requested Top-K.
        result = recommend_jdt(request, top_k=79)
        full_roster = result["recommendations"]
        if result.get("candidate_count") != 79 or len(full_roster) != 79:
            raise ValueError("Member 2 must return all 79 verified JDT candidates.")
        ranked = final_rank_jdt(full_roster, top_k=top_k)
    except (FileNotFoundError, JdtRegistryError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        # Public request values have already passed FastAPI/Pydantic validation;
        # a ValueError here means the saved model/roster output contract failed.
        raise HTTPException(status_code=503, detail=f"JDT recommendation service unavailable: {error}") from error

    # Surface both model stages explicitly while retaining every Member 2 field
    # and evidence object copied through final_rank_jdt.
    recommendations = []
    for item in ranked:
        serialized = dict(item)
        serialized["member2_rank"] = item["rank"]
        serialized["final_rank"] = item["rank"]
        recommendations.append(serialized)
    response = {
        "bug": result["bug"],
        "created_at": result["created_at"],
        "prediction_timestamp": result["prediction_timestamp"],
        "recommendation_source": result["recommendation_source"],
        "candidate_count": result["candidate_count"],
        "recommendations": recommendations,
        "similar_bugs": [],
        "score_types": {
            "final_score": "ordinal rank utility; not probability or model confidence",
            "ml_score": "uncalibrated Phase 4 LinearSVC decision margin",
            "confidence": "heuristic evidence support; uncalibrated",
        },
    }

    fingerprint = _jdt_request_fingerprint(request, top_k)
    if idempotency_key is not None:
        idempotency_key = idempotency_key.strip()
        if not idempotency_key:
            raise HTTPException(status_code=422, detail="Idempotency-Key cannot be blank.")

    bug_payload = dict(result["bug"])
    bug_payload.update({
        "product": "JDT",
        "created_at": result["created_at"],
        "status": "NEW",
        "resolution": None,
        "resolved_at": None,
        "assignee": None,
        "dupe_of": None,
    })
    try:
        with db.connect() as connection:
            # Serialize lookup and insertion so concurrent retries carrying the
            # same key cannot create duplicate JDT submissions.
            connection.execute("BEGIN IMMEDIATE")
            if idempotency_key is not None:
                existing = _existing_jdt_idempotency(connection, idempotency_key)
                if existing is not None:
                    existing_bug_id, existing_fingerprint = existing
                    if existing_fingerprint != fingerprint:
                        raise HTTPException(
                            status_code=409,
                            detail="Idempotency-Key was already used for a different JDT submission.",
                        )
                    stored = _read_jdt_submission(connection, existing_bug_id)
                    if stored is None:
                        raise HTTPException(status_code=503, detail="Stored JDT submission is incomplete.")
                    return stored

            cursor = connection.execute(
                """INSERT INTO bugs
                (product,component,severity,priority,title,description,created_at,resolved_at,
                 status,resolution,assignee,dupe_of)
                VALUES (:product,:component,:severity,:priority,:title,:description,:created_at,
                        :resolved_at,:status,:resolution,:assignee,:dupe_of)""",
                bug_payload,
            )
            bug_id = int(cursor.lastrowid)
            for item in recommendations:
                explanation = dict(item)
                explanation.update({
                    "recommendation_source": result["recommendation_source"],
                    "candidate_count": result["candidate_count"],
                    "prediction_timestamp": result["prediction_timestamp"],
                    "similar_bugs": [],
                    "score_types": response["score_types"],
                    "_persistence": {
                        "idempotency_key": idempotency_key,
                        "request_fingerprint": fingerprint,
                    },
                })
                connection.execute(
                    """INSERT INTO recommendations
                    (created_at,bug_id,product,component,title,description,rank,developer_id,
                     final_score,confidence,status,explanation_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        result["created_at"], bug_id, "JDT", request.component,
                        request.title, request.description, item["final_rank"], item["developer_id"],
                        item["final_score"], item["confidence"], item["status"],
                        json.dumps(explanation, ensure_ascii=False, allow_nan=False),
                    ),
                )
    except sqlite3.Error as error:
        raise HTTPException(
            status_code=503, detail="JDT submission could not be persisted."
        ) from error

    response["bug"] = {"bug_id": bug_id, **bug_payload}
    return response


@app.post("/api/jdt/related-bugs")
def related_jdt_bugs(
    request: JdtRelatedBugRequest,
    top_k: int = Query(10, ge=1, le=50),
):
    """Retrieve semantically related JDT bugs without affecting recommendations."""
    prediction_timestamp = datetime.now(timezone.utc)
    try:
        related = find_jdt_related_bugs(
            request.title,
            request.description,
            component=request.component or "",
            query_timestamp=prediction_timestamp,
            top_k=top_k,
            source_bug_id=request.source_bug_id,
        )
    except JdtRelatedIndexUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail="SBERT is unavailable. Install the configured sentence-transformers dependency.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=503,
            detail=f"JDT related-bug retrieval is unavailable: {error}",
        ) from error

    return {
        "result_type": "related_bugs",
        "prediction_timestamp": prediction_timestamp.isoformat().replace("+00:00", "Z"),
        "similarity_type": "raw cosine similarity; not a probability or duplicate classification",
        "ranking_score_type": "contextual ranking score; not a probability",
        "related_bugs": related,
    }


@app.get("/api/jdt/developers")
def jdt_developers():
    """Return the verified JDT model roster and training-history profiles only."""
    registry = _jdt_registry_or_503()
    items = [_jdt_profile_payload(registry.profiles[developer_id])
             for developer_id in registry.candidate_developer_ids]
    return {"source": "verified_jdt_training_history", "count": len(items), "items": items}


@app.get("/api/jdt/developers/{developer_id}")
def jdt_developer_profile(developer_id: str):
    """Return a single verified JDT training-history profile, if present."""
    registry = _jdt_registry_or_503()
    profile = registry.profiles.get(developer_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="JDT developer not found")
    return {"source": "verified_jdt_training_history", "developer": _jdt_profile_payload(profile)}


@app.get("/api/health")
def health():
    return {"status": "ok", "model_available": Path("data/processed/ml_model.joblib").exists()}


@app.post("/api/bugs")
def submit_bug(request: BugSubmission):
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    payload = {key: (value.strip() if isinstance(value, str) else value) for key, value in payload.items()}
    payload.update({"title": payload["title"].lower(), "description": payload["description"].lower(),
                    "product": payload["product"].casefold(), "component": payload["component"].casefold(),
                    "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "status": "NEW", "resolution": None, "resolved_at": None, "assignee": None,
                    "dupe_of": None})
    try:
        result = run_pipeline(payload, top_k=5)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    with db.connect() as connection:
        cursor = connection.execute("""INSERT INTO bugs
            (product,component,severity,priority,title,description,created_at,resolved_at,status,resolution,assignee,dupe_of)
            VALUES (:product,:component,:severity,:priority,:title,:description,:created_at,:resolved_at,:status,:resolution,:assignee,:dupe_of)""", payload)
        bug_id = int(cursor.lastrowid)
        for item in result["recommendations"]:
            explanation = {"components": item["components"],
                           "feature_evidence": item["feature_evidence"],
                           "explanations": item["explanations"],
                           "summary_explanation": item.get("summary_explanation", ""),
                           "expertise_score": item.get("expertise_score"),
                           "recent_activity_score": item.get("recent_activity_score"),
                           "workload_score": item.get("workload_score"),
                           "bug_similarity_score": item.get("bug_similarity_score"),
                           "confidence_score": item.get("confidence_score"),
                           "confidence_type": item.get("confidence_type"),
                           "evidence_confidence": item.get("evidence_confidence"),
                           "cold_start": bool(item.get("cold_start", False)),
                           "similar_bugs": result["similar_bugs"]}
            connection.execute("""INSERT INTO recommendations
                (created_at,bug_id,product,component,title,description,rank,developer_id,
                 final_score,confidence,status,explanation_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (result["created_at"], bug_id, payload["product"], payload["component"],
                 payload["title"], payload["description"], item["rank"], item["developer_id"],
                 item["final_score"], item["confidence"], item["status"],
                 json.dumps(explanation, ensure_ascii=False)))
    result["bug"] = {"bug_id": bug_id, **payload}
    return result


@app.get("/api/bugs")
def bug_history(limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    with db.connect() as connection:
        rows = connection.execute("""SELECT b.bug_id,b.product,b.component,b.title,b.created_at,
            COUNT(r.rec_id) AS recommendation_count, MAX(r.confidence) AS top_confidence
            FROM bugs b LEFT JOIN recommendations r ON r.bug_id=b.bug_id
            GROUP BY b.bug_id ORDER BY b.created_at DESC LIMIT ? OFFSET ?""", (limit, offset)).fetchall()
        total = connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0]
    return {"total": total, "items": [dict(row) for row in rows]}


@app.get("/api/bugs/{bug_id}")
def bug_detail(bug_id: int):
    with db.connect() as connection:
        bug = connection.execute("SELECT * FROM bugs WHERE bug_id=?", (bug_id,)).fetchone()
        if not bug:
            raise HTTPException(status_code=404, detail="Bug not found")
        recs = connection.execute("""SELECT r.*,d.name FROM recommendations r
            LEFT JOIN developers d USING(developer_id) WHERE r.bug_id=? ORDER BY r.rank""", (bug_id,)).fetchall()
    payload = dict(bug)
    try:
        if str(payload.get("product", "")).casefold() == "jdt":
            similar = []
        else:
            similar = find_similar(payload["title"], payload["description"], payload["product"],
                                   payload["component"], 3)
    except FileNotFoundError:
        similar = []
    recommendations = []
    for row in recs:
        item = dict(row)
        explanation = json.loads(item.pop("explanation_json"))
        item.update(explanation)
        recommendations.append(item)
    return {"bug": payload, "recommendations": recommendations, "similar_bugs": similar}


@app.get("/api/developers")
def developers():
    with db.connect() as connection:
        rows = connection.execute("""SELECT d.developer_id,d.name,d.email,
            COALESCE(SUM(s.resolved_count),0) AS total_resolved,
            (SELECT open_bug_count FROM workload w WHERE w.developer_id=d.developer_id) AS open_bug_count
            FROM developers d LEFT JOIN developer_component_stats s USING(developer_id)
            GROUP BY d.developer_id ORDER BY total_resolved DESC,d.name""").fetchall()
    return {"items": [dict(row) for row in rows]}


@app.get("/api/developers/{developer_id}")
def developer_profile(developer_id: str):
    with db.connect() as connection:
        row = connection.execute("SELECT * FROM developers WHERE developer_id=?", (developer_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Developer not found")
        stats = connection.execute("""SELECT product,component,resolved_count,last_activity_at
            FROM developer_component_stats WHERE developer_id=? ORDER BY resolved_count DESC""",
                                   (developer_id,)).fetchall()
        workload = connection.execute("SELECT open_bug_count FROM workload WHERE developer_id=?",
                                      (developer_id,)).fetchone()
    return {"developer": dict(row), "component_stats": [dict(item) for item in stats],
            "open_bug_count": workload[0] if workload else None}


@app.get("/api/dashboard")
def dashboard():
    with db.connect() as connection:
        total_bugs = connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0]
        recommendation_count = connection.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0]
        average = connection.execute("SELECT AVG(confidence) FROM recommendations").fetchone()[0] or 0.0
        statuses = connection.execute("SELECT status,COUNT(*) AS count FROM recommendations GROUP BY status").fetchall()
        resolved = connection.execute("SELECT COUNT(*) FROM bugs WHERE UPPER(status) IN ('RESOLVED','VERIFIED','CLOSED')").fetchone()[0]
        developers_count = connection.execute("SELECT COUNT(*) FROM developers").fetchone()[0]
    return {"total_bugs": total_bugs, "resolved_bugs": resolved,
            "recommendation_count": recommendation_count, "average_confidence": float(average),
            "developer_count": developers_count,
            "status_breakdown": {row["status"]: row["count"] for row in statuses}}


@app.get("/api/overview")
def overview():
    database_path = Path(db.DB_PATH).resolve()
    connection = sqlite3.connect(f"{database_path.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        total_bugs = connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0]
        resolved_bugs = connection.execute(
            "SELECT COUNT(*) FROM bugs WHERE UPPER(status) IN ('RESOLVED','VERIFIED','CLOSED')"
        ).fetchone()[0]
        recommendation_count = connection.execute(
            "SELECT COUNT(*) FROM recommendations"
        ).fetchone()[0]
        statuses = connection.execute(
            "SELECT status,COUNT(*) AS count FROM recommendations GROUP BY status"
        ).fetchall()
        database_developer_count = connection.execute(
            "SELECT COUNT(*) FROM developers"
        ).fetchone()[0]
        recent_reports = connection.execute("""SELECT b.bug_id,b.product,b.component,b.title,b.created_at,
            COUNT(r.rec_id) AS recommendation_count, MAX(r.confidence) AS top_confidence
            FROM bugs b LEFT JOIN recommendations r ON r.bug_id=b.bug_id
            GROUP BY b.bug_id ORDER BY b.created_at DESC LIMIT 10""").fetchall()
    finally:
        connection.close()

    jdt_developer_count = len(_jdt_registry_or_503().candidate_developer_ids)
    return {
        "total_bugs": total_bugs,
        "resolved_bugs": resolved_bugs,
        "unresolved_bugs": total_bugs - resolved_bugs,
        "recommendation_count": recommendation_count,
        "developer_count": database_developer_count + jdt_developer_count,
        "status_breakdown": {row["status"]: row["count"] for row in statuses},
        "recent_reports": [dict(row) for row in recent_reports],
    }


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@app.get("/api/evaluation/latest")
def latest_evaluation():
    """Return the newest saved chronological evaluation JSON without running evaluation."""
    if not EVALUATION_RESULTS_DIR.is_dir():
        raise HTTPException(status_code=404, detail="No evaluation results saved yet")

    candidates = []
    for path in EVALUATION_RESULTS_DIR.rglob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(payload, dict):
            continue
        if "configured_scoring" not in payload or "frequency_baseline" not in payload:
            continue
        candidates.append((path.stat().st_mtime, path, payload))

    if not candidates:
        raise HTTPException(status_code=404, detail="No evaluation results saved yet")

    _, path, payload = max(candidates, key=lambda candidate: candidate[0])
    response = dict(payload)
    response.setdefault("last_updated", datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z"))
    return response


@app.get("/api/config/scoring")
def scoring_config():
    """Return only the public scoring configuration subset."""
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file) or {}
    ranking = config.get("ranking", {})
    duplicate_detection = config.get("duplicate_detection", {})
    return {
        "weights": dict(ranking.get("weights", {})),
        "hybrid_weights": dict(ranking.get("hybrid_weights", {})),
        "recency_half_life_days": ranking.get("recency_half_life_days"),
        "cold_start_history_threshold": ranking.get("cold_start_history_threshold"),
        "duplicate_cosine_threshold": duplicate_detection.get("cosine_threshold"),
    }


def _is_demo_record(value: Any) -> bool:
    """Check if a value indicates a demo/synthetic record."""
    if value is None:
        return False
    s = str(value).lower()
    return "synthetic" in s or "example" in s or "demo" in s


@app.get("/api/workload")
def workload_summary(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0)
):
    """Developer workload summary with distribution statistics."""
    with db.connect() as connection:
        rows = connection.execute("""SELECT d.developer_id, d.name, d.email,
            w.open_bug_count,
            COALESCE(SUM(s.resolved_count), 0) AS total_resolved,
            COUNT(s.component) AS component_count
            FROM developers d
            LEFT JOIN workload w ON w.developer_id = d.developer_id
            LEFT JOIN developer_component_stats s ON s.developer_id = d.developer_id
            GROUP BY d.developer_id
            ORDER BY w.open_bug_count DESC NULLS LAST, d.name
            LIMIT ? OFFSET ?""", (limit, offset)).fetchall()
        total = connection.execute("SELECT COUNT(*) FROM developers").fetchone()[0]

        # Workload distribution
        dist_rows = connection.execute("""SELECT
            CASE
                WHEN w.open_bug_count IS NULL THEN 'unknown'
                WHEN w.open_bug_count = 0 THEN 'optimal'
                WHEN w.open_bug_count <= 5 THEN 'manageable'
                WHEN w.open_bug_count <= 10 THEN 'moderate'
                ELSE 'heavy'
            END AS tier,
            COUNT(*) AS count
            FROM developers d
            LEFT JOIN workload w ON w.developer_id = d.developer_id
            GROUP BY tier""").fetchall()

        # Check for demo data
        demo_check = connection.execute("SELECT COUNT(*) FROM developers WHERE developer_id LIKE '%synthetic%' OR developer_id LIKE '%example%'").fetchone()[0]

    items = []
    for row in rows:
        item = dict(row)
        obc = item.get("open_bug_count")
        if obc is None:
            item["workload_tier"] = "unknown"
            item["workload_label"] = "Unknown (not recorded)"
        elif obc == 0:
            item["workload_tier"] = "optimal"
            item["workload_label"] = "Optimal (0 open bugs)"
        elif obc <= 5:
            item["workload_tier"] = "manageable"
            item["workload_label"] = f"Manageable ({obc} open bugs)"
        elif obc <= 10:
            item["workload_tier"] = "moderate"
            item["workload_label"] = f"Moderate ({obc} open bugs)"
        else:
            item["workload_tier"] = "heavy"
            item["workload_label"] = f"Heavy ({obc} open bugs)"
        item["is_demo_data"] = _is_demo_record(item.get("developer_id")) or _is_demo_record(item.get("email"))
        items.append(item)

    distribution = {row["tier"]: row["count"] for row in dist_rows}

    return {
        "total_developers": total,
        "items": items,
        "workload_distribution": distribution,
        "demo_data_notice": "Some records contain synthetic identifiers and are marked as DEMO DATA" if demo_check > 0 else None
    }


@app.get("/api/recommendations")
def recommendation_history(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None),
    developer_id: str | None = Query(None),
    bug_id: int | None = Query(None)
):
    """Historical ML recommendation records (not confirmed assignments)."""
    with db.connect() as connection:
        where_clauses = []
        params = []
        if status:
            where_clauses.append("r.status = ?")
            params.append(status)
        if developer_id:
            where_clauses.append("r.developer_id = ?")
            params.append(developer_id)
        if bug_id:
            where_clauses.append("r.bug_id = ?")
            params.append(bug_id)

        where_sql = "WHERE " + " AND ".join(where_clauses) if where_clauses else ""

        rows = connection.execute(f"""SELECT r.rec_id, r.created_at, r.bug_id, r.product, r.component,
            r.title, r.description, r.rank, r.developer_id, d.name AS developer_name,
            r.final_score, r.confidence, r.status, r.explanation_json
            FROM recommendations r
            LEFT JOIN developers d ON d.developer_id = r.developer_id
            {where_sql}
            ORDER BY r.created_at DESC, r.rank
            LIMIT ? OFFSET ?""", (*params, limit, offset)).fetchall()

        total = connection.execute(f"""SELECT COUNT(*) FROM recommendations r {where_sql}""", params).fetchone()[0]

        # Status breakdown for filters
        status_rows = connection.execute("SELECT status, COUNT(*) AS count FROM recommendations GROUP BY status").fetchall()

        # Demo data check
        demo_check = connection.execute("""SELECT COUNT(*) FROM recommendations r
            LEFT JOIN developers d ON d.developer_id = r.developer_id
            WHERE d.developer_id LIKE '%synthetic%' OR d.developer_id LIKE '%example%'""").fetchone()[0]

    items = []
    for row in rows:
        item = dict(row)
        explanation = json.loads(item.pop("explanation_json") or "{}")
        for field in ("confidence_type", "evidence_confidence", "cold_start"):
            if field in explanation:
                item[field] = explanation[field]
        item["is_demo_data"] = _is_demo_record(item.get("developer_id")) or _is_demo_record(item.get("developer_name"))
        # These are ML recommendations, not confirmed assignments
        item["record_type"] = "ml_recommendation"
        items.append(item)

    return {
        "total": total,
        "items": items,
        "status_breakdown": {row["status"]: row["count"] for row in status_rows},
        "filters_applied": {"status": status, "developer_id": developer_id, "bug_id": bug_id},
        "notice": "These are ML-generated developer recommendations, not confirmed human assignments.",
        "demo_data_notice": "Some records contain synthetic identifiers and are marked as DEMO DATA" if demo_check > 0 else None
    }


@app.get("/recommendations/{bug_id}")
@app.get("/api/recommendations/{bug_id}")
def recommendation_results(bug_id: int):
    """Full ML recommendation results for a specific bug report."""
    with db.connect() as connection:
        bug = connection.execute("SELECT * FROM bugs WHERE bug_id=?", (bug_id,)).fetchone()
        if not bug:
            raise HTTPException(status_code=404, detail="Bug not found")

        recs = connection.execute("""SELECT r.*, d.name FROM recommendations r
            LEFT JOIN developers d USING(developer_id) WHERE r.bug_id=? ORDER BY r.rank""", (bug_id,)).fetchall()

        # Check for demo data
        demo_check = connection.execute("""SELECT COUNT(*) FROM recommendations r
            LEFT JOIN developers d ON d.developer_id = r.developer_id
            WHERE r.bug_id = ? AND (d.developer_id LIKE '%synthetic%' OR d.developer_id LIKE '%example%')""",
            (bug_id,)).fetchone()[0]

    payload = dict(bug)
    recommendations = []
    for row in recs:
        item = dict(row)
        explanation = json.loads(item.pop("explanation_json")) if item.get("explanation_json") else {}
        item.update(explanation)
        item["is_demo_data"] = _is_demo_record(item.get("developer_id")) or _is_demo_record(item.get("name"))
        item["record_type"] = "ml_recommendation"
        recommendations.append(item)

    similar = recommendations[0].get("similar_bugs", []) if recommendations else []
    return {
        "bug": payload,
        "recommendations": recommendations,
        "similar_bugs": similar,
        "notice": "These are ML-generated developer recommendations ranked by the BugWise model. They are not confirmed assignments.",
        "demo_data_notice": "Some records contain synthetic identifiers and are marked as DEMO DATA" if demo_check > 0 else None
    }


@app.post("/feedback")
@app.post("/api/feedback")
def create_feedback(request: RecommendationFeedback):
    """Record a human accept/reject decision for a persisted recommendation."""
    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        with db.connect() as connection:
            recommendation = connection.execute(
                "SELECT rec_id FROM recommendations WHERE rec_id = ? AND developer_id = ?",
                (request.recommendation_id, request.developer_id),
            ).fetchone()
            if recommendation is None:
                raise HTTPException(
                    status_code=404,
                    detail="Recommendation not found for the specified developer.",
                )
            cursor = connection.execute(
                "INSERT INTO feedback (recommendation_id, developer_id, action, created_at) "
                "VALUES (?, ?, ?, ?)",
                (request.recommendation_id, request.developer_id, request.action, created_at),
            )
            feedback_id = int(cursor.lastrowid)
    except sqlite3.Error as error:
        raise HTTPException(status_code=503, detail="Feedback could not be persisted.") from error
    return {
        "feedback_id": feedback_id,
        "recommendation_id": request.recommendation_id,
        "developer_id": request.developer_id,
        "action": request.action,
        "created_at": created_at,
    }


@app.get("/api/explainability/{bug_id}")
def explainability(bug_id: int):
    """Deep-dive explainability for ML recommendations on a bug report."""
    with db.connect() as connection:
        bug = connection.execute("SELECT * FROM bugs WHERE bug_id=?", (bug_id,)).fetchone()
        if not bug:
            raise HTTPException(status_code=404, detail="Bug not found")

        recs = connection.execute("""SELECT r.*, d.name FROM recommendations r
            LEFT JOIN developers d USING(developer_id) WHERE r.bug_id=? ORDER BY r.rank""", (bug_id,)).fetchall()

    payload = dict(bug)
    explained = []
    for row in recs:
        item = dict(row)
        explanation = json.loads(item.pop("explanation_json")) if item.get("explanation_json") else {}

        # Extract model contributions if available (LinearSVC feature-group contributions)
        model_contribution = explanation.get("model_contribution")
        feature_groups = None
        if isinstance(model_contribution, dict):
            feature_groups = model_contribution.get("feature_group_contributions")

        # Extract feature evidence and explanations
        feature_evidence = explanation.get("feature_evidence", {})
        explanations_list = explanation.get("explanations", [])
        summary = explanation.get("summary_explanation", "")
        component_scores = explanation.get("components", {})

        explained.append({
            "developer_id": item.get("developer_id"),
            "developer_name": item.get("name"),
            "rank": item.get("rank"),
            "final_score": item.get("final_score"),
            "confidence": item.get("confidence"),
            "status": item.get("status"),
            "component_scores": component_scores,
            "feature_evidence": feature_evidence,
            "explanations": explanations_list,
            "summary_explanation": summary,
            "model_contribution": {
                "available": feature_groups is not None,
                "method": "LinearSVC additive grouped feature contributions (x_i * coefficient_i)" if feature_groups else None,
                "feature_group_contributions": feature_groups,
                "decision_margin": model_contribution.get("decision_margin") if model_contribution else None,
                "intercept": model_contribution.get("intercept") if model_contribution else None,
            } if feature_groups else {
                "available": False,
                "note": "Model contribution data not stored for this recommendation"
            },
            "is_demo_data": _is_demo_record(item.get("developer_id")) or _is_demo_record(item.get("name"))
        })

    return {
        "bug": payload,
        "recommendations": explained,
        "notice": "Explanations are derived from stored feature evidence and LinearSVC model contributions. No SHAP, LIME, or calibrated probabilities are computed.",
        "demo_data_notice": "Some records contain synthetic identifiers and are marked as DEMO DATA" if any(r["is_demo_data"] for r in explained) else None
    }


@app.get("/api/analytics")
def analytics():
    """Aggregated statistics for reports and analytics dashboard."""
    with db.connect() as connection:
        # Bug statistics
        total_bugs = connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0]
        open_bugs = connection.execute("SELECT COUNT(*) FROM bugs WHERE UPPER(status) NOT IN ('RESOLVED','VERIFIED','CLOSED')").fetchone()[0]
        closed_bugs = connection.execute("SELECT COUNT(*) FROM bugs WHERE UPPER(status) IN ('RESOLVED','VERIFIED','CLOSED')").fetchone()[0]

        # Priority distribution
        priority_rows = connection.execute("""SELECT COALESCE(priority, 'unknown') AS priority, COUNT(*) AS count
            FROM bugs GROUP BY priority ORDER BY count DESC""").fetchall()

        # Severity distribution
        severity_rows = connection.execute("""SELECT COALESCE(severity, 'unknown') AS severity, COUNT(*) AS count
            FROM bugs GROUP BY severity ORDER BY count DESC""").fetchall()

        # Component distribution
        component_rows = connection.execute("""SELECT product, component, COUNT(*) AS count
            FROM bugs GROUP BY product, component ORDER BY count DESC""").fetchall()

        # Developer statistics
        total_developers = connection.execute("SELECT COUNT(*) FROM developers").fetchone()[0]

        # Workload distribution
        workload_rows = connection.execute("""SELECT
            CASE
                WHEN w.open_bug_count IS NULL THEN 'unknown'
                WHEN w.open_bug_count = 0 THEN 'optimal'
                WHEN w.open_bug_count <= 5 THEN 'manageable'
                WHEN w.open_bug_count <= 10 THEN 'moderate'
                ELSE 'heavy'
            END AS tier,
            COUNT(*) AS count
            FROM developers d
            LEFT JOIN workload w ON w.developer_id = d.developer_id
            GROUP BY tier""").fetchall()

        # Recommendation statistics
        total_recommendations = connection.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0]
        avg_confidence = connection.execute("SELECT AVG(confidence) FROM recommendations").fetchone()[0] or 0.0
        status_rows = connection.execute("SELECT status, COUNT(*) AS count FROM recommendations GROUP BY status").fetchall()

        # Top developers by recommendation count
        top_dev_rows = connection.execute("""SELECT r.developer_id, d.name, COUNT(*) AS rec_count,
            AVG(r.final_score) AS avg_score, AVG(r.confidence) AS avg_conf
            FROM recommendations r
            LEFT JOIN developers d ON d.developer_id = r.developer_id
            GROUP BY r.developer_id
            ORDER BY rec_count DESC
            LIMIT 10""").fetchall()

        # Demo data checks
        demo_bugs = connection.execute("SELECT COUNT(*) FROM bugs WHERE product LIKE '%synthetic%' OR component LIKE '%synthetic%' OR title LIKE '%synthetic%'").fetchone()[0]
        demo_devs = connection.execute("SELECT COUNT(*) FROM developers WHERE developer_id LIKE '%synthetic%' OR developer_id LIKE '%example%'").fetchone()[0]
        demo_recs = connection.execute("""SELECT COUNT(*) FROM recommendations r
            LEFT JOIN developers d ON d.developer_id = r.developer_id
            WHERE d.developer_id LIKE '%synthetic%' OR d.developer_id LIKE '%example%'""").fetchone()[0]

    return {
        "bugs": {
            "total": total_bugs,
            "open": open_bugs,
            "closed": closed_bugs,
            "priority_distribution": {row["priority"]: row["count"] for row in priority_rows},
            "severity_distribution": {row["severity"]: row["count"] for row in severity_rows},
            "component_distribution": [{"product": row["product"], "component": row["component"], "count": row["count"]} for row in component_rows]
        },
        "developers": {
            "total": total_developers,
            "workload_distribution": {row["tier"]: row["count"] for row in workload_rows}
        },
        "recommendations": {
            "total": total_recommendations,
            "average_confidence": float(avg_confidence),
            "status_breakdown": {row["status"]: row["count"] for row in status_rows},
            "top_developers": [
                {
                    "developer_id": row["developer_id"],
                    "name": row["name"],
                    "recommendation_count": row["rec_count"],
                    "average_final_score": float(row["avg_score"]) if row["avg_score"] else 0.0,
                    "average_confidence": float(row["avg_conf"]) if row["avg_conf"] else 0.0
                }
                for row in top_dev_rows
            ]
        },
        "data_quality": {
            "demo_bug_records": demo_bugs,
            "demo_developer_records": demo_devs,
            "demo_recommendation_records": demo_recs,
            "note": "Records with synthetic/example identifiers are classified as DEMO DATA and should not be treated as genuine Eclipse project data."
        }
    }


@app.get("/bugs/{bug_id}", include_in_schema=False)
def recommendation_detail_page(bug_id: int):
    """Serve the compiled React shell for a direct /bugs/{id} page load."""
    index_path = Path(__file__).resolve().parents[2] / "frontend" / "dist" / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=503, detail="Frontend build is unavailable; run the Vite production build.")
    return FileResponse(index_path, media_type="text/html")


_frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")
