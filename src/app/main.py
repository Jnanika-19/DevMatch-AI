"""BugWise FastAPI application."""

from __future__ import annotations

import json
import base64
import hashlib
import hmac
import html
import inspect
import logging
import os
import re
import secrets
import sqlite3
import time
from threading import Lock
from urllib.parse import urlencode, unquote, urlsplit
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Mapping
from math import isfinite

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
from src.app.jdt_adapter import COMPONENTS as JDT_COMPONENTS, JdtBugRequest, RECOMMENDATION_SOURCE as JDT_RECOMMENDATION_SOURCE, recommend_jdt
from src.app.jdt_registry import JdtDeveloperProfile, JdtRegistryError, load_default_jdt_registry
from src.app import jdt_workload
from src.app.pipeline import _historical_activity_snapshot, _recent_activity_history, run_pipeline
from src.app.schemas import BugMetadataExtractionRequest, BugSubmission, JdtRelatedBugRequest, RecommendationAssignment, RecommendationFeedback, TaskSubmission, DeveloperMappingRequest, TaskAdminAction
from src.app.metadata_extraction import extract_bug_metadata
from src.app.document_analysis import MAX_UPLOAD_BYTES, DocumentAnalysisError, analyze_bug_report_document
from src.bugsim.jdt_related import JdtRelatedIndexUnavailable, find_jdt_related_bugs
from src.bugsim.similarity import exclude_query_bug, find_similar
from src.scoring.engine import final_rank_jdt

GENERAL_RECOMMENDATION_SOURCE = "general_recommender"
UNKNOWN_RECOMMENDATION_SOURCE = "unknown_legacy"


def _recommendation_source(recommendations: list[dict[str, Any]]) -> str:
    """Return the persisted recommendation workflow, inferring only strong legacy signatures."""
    if not recommendations:
        return UNKNOWN_RECOMMENDATION_SOURCE

    declared_sources = [item.get("recommendation_source") for item in recommendations]
    if any(source is not None for source in declared_sources):
        if (all(source == JDT_RECOMMENDATION_SOURCE for source in declared_sources)
                or all(source == GENERAL_RECOMMENDATION_SOURCE for source in declared_sources)):
            return str(declared_sources[0])
        return UNKNOWN_RECOMMENDATION_SOURCE

    def is_jdt_record(item: Mapping[str, Any]) -> bool:
        score = item.get("ml_score")
        evidence = item.get("member2_evidence") or item.get("evidence")
        return (
            isinstance(score, (int, float)) and not isinstance(score, bool)
            and isfinite(float(score))
            and item.get("ml_score_type") == "uncalibrated Phase 4 LinearSVC decision margin"
            and isinstance(evidence, Mapping)
            and {"verified_component_assignment_count", "days_since_last_component"}.issubset(evidence)
        )

    def is_general_record(item: Mapping[str, Any]) -> bool:
        evidence = item.get("feature_evidence")
        return (
            "ml_score" not in item
            and isinstance(evidence, Mapping)
            and isinstance(item.get("components"), Mapping)
            and bool({"tfidf_sim", "component_resolved_count", "temporal_component_resolved_count"}
                     .intersection(evidence))
        )

    if all(is_jdt_record(item) for item in recommendations):
        return JDT_RECOMMENDATION_SOURCE
    if all(is_general_record(item) for item in recommendations):
        return GENERAL_RECOMMENDATION_SOURCE
    return UNKNOWN_RECOMMENDATION_SOURCE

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
    "/logout",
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


def _google_frontend_origin(request: Request, *, callback_hostname: str = "") -> str:
    referer = request.headers.get("referer", "")
    parsed = urlsplit(referer)
    origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else ""
    if origin not in GOOGLE_FRONTEND_ORIGINS:
        return ""
    if callback_hostname and (parsed.hostname or "").lower() != callback_hostname.lower():
        return ""
    return origin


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
        verify_kwargs: dict[str, Any] = {"audience": client_id}
        if "clock_skew_in_seconds" in inspect.signature(google_id_token.verify_oauth2_token).parameters:
            verify_kwargs["clock_skew_in_seconds"] = 10
        claims = google_id_token.verify_oauth2_token(
            id_token,
            GoogleAuthRequest(),
            **verify_kwargs,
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
    password_hash = _hash_password(secrets.token_urlsafe(48))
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
                    0,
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
    normalized_path = parsed.path.rstrip("/") or "/"
    if normalized_path in {"/login", "/logout"} or normalized_path.startswith("/auth/"):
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
        forwarded_proto = next(
            (
                value.decode("latin-1").split(",", 1)[0].strip().lower()
                for name, value in scope.get("headers", [])
                if name.lower() == b"x-forwarded-proto"
            ),
            "",
        )
        hostname = (urlsplit(f"//{host_header}").hostname or "").lower()
        is_https = scope.get("scheme") == "https" or forwarded_proto == "https"
        secure_cookie = is_https or (
            hostname not in {"localhost", "127.0.0.1", "::1"}
            and not hostname.endswith(".localhost")
        )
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
    logger.info("Administrator privileges are managed from persisted account records.")

    if not _session_signing_is_configured():
        logger.error(
            "DEVMATCH_SESSION_SECRET is missing; "
            "sign-in and session creation are disabled."
        )

    if not email_otp.email_service_is_configured():
        logger.info(
            "Email delivery is not configured (optional while verification is disabled). "
            "Configure RESEND_API_KEY and RESEND_FROM_EMAIL to enable email links."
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
            "SELECT user_id, password_hash, is_verified, is_admin FROM auth_users WHERE email = ?",
            (email,),
        ).fetchone()
    if account is not None:
        # Mandatory email verification is temporarily disabled for normal login
        # so both existing unverified accounts and new registrations can sign in.
        account_allowed = True
        password_matches = _password_matches(password, str(account["password_hash"]))
        authenticated_user_id = int(account["user_id"]) if password_matches else None
        authenticated_is_admin = bool(account["is_admin"]) if password_matches else False
    else:
        password_matches = False
        account_allowed = email_matches
        authenticated_user_id = None
        authenticated_is_admin = False
    if not (account_allowed and password_matches):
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
    request.session.update({
        "authenticated": True,
        "email": email,
        "is_admin": authenticated_is_admin,
    })
    if authenticated_user_id is not None:
        request.session["user_id"] = authenticated_user_id
    _FAILED_LOGIN_ATTEMPTS.pop(client_ip, None)
    _LOGIN_LOCKOUTS.pop(client_ip, None)
    next_path = _safe_next_path(payload.get("next") or request.query_params.get("next"))
    if form_submission:
        return RedirectResponse(next_path, status_code=303)
    return JSONResponse({"next": next_path})


@app.get("/api/auth/me")
def authenticated_user(request: Request):
    """Return the current session's display identity, never authentication secrets."""
    if not _auth_environment_is_configured() or request.session.get("authenticated") is not True:
        raise HTTPException(status_code=401, detail="Not authenticated")

    session_email = _normalize_email(request.session.get("email"))
    session_user_id = request.session.get("user_id")
    account = None
    if isinstance(session_user_id, int) and not isinstance(session_user_id, bool):
        with db.connect() as connection:
            account = connection.execute(
                "SELECT user_id, name, email, is_verified, is_admin FROM auth_users WHERE user_id = ?",
                (session_user_id,),
            ).fetchone()
    if account is None and session_email:
        with db.connect() as connection:
            account = connection.execute(
                "SELECT user_id, name, email, is_verified, is_admin FROM auth_users WHERE email = ?",
                (session_email,),
            ).fetchone()

    if account is not None:
        name = str(account["name"] or "").strip()
        if name:
            with db.connect() as connection:
                mapping = connection.execute(
                    "SELECT developer_id FROM account_developer_mappings WHERE user_id=?",
                    (account["user_id"],),
                ).fetchone()
            return {
                "user_id": account["user_id"], "name": name, "email": str(account["email"]),
                "is_verified": bool(account["is_verified"]),
                "is_admin": bool(account["is_admin"]),
                "developer_id": mapping["developer_id"] if mapping else None,
            }
        session_email = _normalize_email(account["email"]) or session_email

    # Older session cookies could contain only the authenticated flag. Do not
    # present a generic placeholder as if it identified the signed-in account.
    if not session_email:
        raise HTTPException(status_code=401, detail="Please sign in again to identify your account.")

    fallback_name = "Signed-in user"
    local_name = session_email.split("@", 1)[0]
    fallback_name = " ".join(
        part for part in re.split(r"[._-]+", local_name) if part
    ).title() or fallback_name
    return {"name": fallback_name, "email": session_email, "is_verified": False, "is_admin": False, "developer_id": None}


@app.get("/auth/google/login")
async def google_login(request: Request):
    safe_next = _safe_next_path(request.query_params.get("next"))
    if not _auth_environment_is_configured():
        logger.warning("Google Sign-In is unavailable because session signing is not configured.")
        return _google_login_redirect(_google_frontend_origin(request), "unavailable")
    try:
        client_id, _, redirect_uri = _google_oauth_settings()
    except ValueError:
        logger.warning("Google Sign-In is unavailable because its server configuration is incomplete or invalid.")
        return _google_login_redirect(_google_frontend_origin(request), "unavailable")

    redirect_parts = urlsplit(redirect_uri)
    callback_hostname = (redirect_parts.hostname or "").lower()
    request_hostname = (urlsplit(f"//{request.headers.get('host', '')}").hostname or "").lower()
    loopback_hosts = {"localhost", "127.0.0.1", "::1"}
    if (
        request_hostname in loopback_hosts
        and callback_hostname in loopback_hosts
        and request_hostname != callback_hostname
    ):
        # Browsers do not share session cookies between localhost and 127.0.0.1.
        # Canonicalize onto the callback host before setting the OAuth state cookie.
        canonical_login = f"{redirect_parts.scheme}://{redirect_parts.netloc}/auth/google/login"
        if safe_next != "/":
            canonical_login += "?" + urlencode({"next": safe_next})
        return RedirectResponse(canonical_login, status_code=302)

    origin = _google_frontend_origin(request, callback_hostname=callback_hostname)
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
    request.session["google_oauth_next"] = safe_next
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
    except (requests.RequestException, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        if isinstance(error, requests.HTTPError) and error.response is not None:
            logger.warning(
                "Google Sign-In callback could not authenticate the account (HTTP %s).",
                error.response.status_code,
            )
        else:
            logger.warning(
                "Google Sign-In callback could not authenticate the account (%s).",
                type(error).__name__,
            )
        return _google_login_redirect(origin if isinstance(origin, str) else "", "failed")

    with db.connect() as connection:
        account = connection.execute(
            "SELECT is_admin FROM auth_users WHERE user_id=?", (user_id,)
        ).fetchone()
    request.session.clear()
    request.session.update({
        "authenticated": True,
        "email": email,
        "user_id": user_id,
        "is_admin": bool(account["is_admin"]) if account else False,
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

    email_service_configured = email_otp.email_service_is_configured()
    verification_email_sent = False
    if verification_user_id is not None and email_service_configured:
        try:
            await _issue_auth_email_link(
                email,
                verification_user_id,
                "email_verification",
                _client_ip(request),
            )
            verification_email_sent = True
        except email_otp.EmailServiceNotConfigured:
            logger.info("Verification-link email service is not configured; continuing without mandatory email verification.")
        except email_otp.EmailDeliveryFailed as error:
            logger.warning("Verification-link email delivery failed (%s).", str(error))
        except HTTPException as error:
            logger.warning("Verification-link request could not be completed (status=%s).", error.status_code)
        except ValueError:
            logger.error("DEVMATCH_PUBLIC_BASE_URL is missing or invalid.")
    elif verification_user_id is not None:
        logger.info("Registration completed without sending a verification link because email delivery is not configured.")
    return JSONResponse(
        {
            "detail": (
                "If this address is eligible, a verification link may be sent."
                if email_service_configured
                else "If this address is eligible, you can sign in now; a verification link is optional while email delivery is unconfigured."
            ),
            "verification_required": False,
            "verification_email_sent": verification_email_sent,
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
        eligible = account is not None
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
            "SELECT email FROM auth_users WHERE user_id = ?",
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
                "SELECT email FROM auth_users WHERE user_id = ?",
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
        serialized["recommendation_source"] = result["recommendation_source"]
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


def _jdt_workload_response(*, force_refresh: bool = False) -> dict[str, Any]:
    try:
        return jdt_workload.get_jdt_workload(force_refresh=force_refresh)
    except (FileNotFoundError, JdtRegistryError) as error:
        raise HTTPException(
            status_code=503,
            detail="The verified JDT developer roster is unavailable.",
        ) from error


@app.get("/api/jdt/workload")
def jdt_workload_snapshot():
    """Return informational live workload; this data never affects ranking."""
    return _jdt_workload_response()


@app.post("/api/jdt/workload/refresh")
def refresh_jdt_workload():
    """Explicitly refresh the cached Bugzilla workload snapshot."""
    return _jdt_workload_response(force_refresh=True)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_available": Path("data/processed/ml_model.joblib").exists()}


@app.post("/api/metadata/extract")
def extract_submission_metadata(request: BugMetadataExtractionRequest):
    """Preview conservative metadata extraction without writing a bug record."""
    with db.connect() as connection:
        rows = connection.execute(
            "SELECT DISTINCT product, component FROM bugs WHERE product IS NOT NULL OR component IS NOT NULL"
        ).fetchall()
    products = [str(row["product"]) for row in rows if row["product"]]
    components = [str(row["component"]) for row in rows if row["component"]]
    if request.workflow == "jdt":
        products = ["JDT"]
        components = list(JDT_COMPONENTS)
    return extract_bug_metadata(
        request.title,
        request.description,
        products=products,
        components=components,
    )


@app.post("/api/metadata/analyze-document")
async def analyze_submission_document(request: Request):
    """Read and analyze one bounded document upload without saving the file."""
    declared_length = request.headers.get("content-length")
    if declared_length:
        try:
            if int(declared_length) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="The document exceeds the 5 MB upload limit.")
        except ValueError as error:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from error

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="The document exceeds the 5 MB upload limit.")
        chunks.append(chunk)

    encoded_name = request.headers.get("x-upload-filename", "")
    if not encoded_name:
        raise HTTPException(status_code=400, detail="The uploaded document filename is missing.")
    filename = unquote(encoded_name)
    content_type = request.headers.get("content-type", "")
    with db.connect() as connection:
        rows = connection.execute(
            "SELECT DISTINCT product, component FROM bugs WHERE product IS NOT NULL OR component IS NOT NULL"
        ).fetchall()
    products = [str(row["product"]) for row in rows if row["product"]]
    components = [str(row["component"]) for row in rows if row["component"]]
    if request.query_params.get("workflow") == "jdt":
        products = ["JDT"]
        components = list(JDT_COMPONENTS)
    try:
        return analyze_bug_report_document(
            filename, content_type, b"".join(chunks), products=products, components=components
        )
    except DocumentAnalysisError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/bugs")
def submit_bug(request: BugSubmission, top_k: int = Query(default=5, ge=5, le=10)):
    if top_k not in {5, 10}:
        raise HTTPException(status_code=422, detail="top_k must be 5 or 10.")
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    payload = {key: (value.strip() if isinstance(value, str) else value) for key, value in payload.items()}
    if str(payload.get("product") or "").casefold() == "jdt":
        raise HTTPException(
            status_code=422,
            detail="JDT reports must be submitted through the JDT assignment workflow.",
        )
    payload.update({"title": payload["title"].lower(), "description": payload["description"].lower(),
                    "product": payload["product"].casefold(), "component": payload["component"].casefold(),
                    "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "status": "NEW", "resolution": None, "resolved_at": None, "assignee": None,
                    "dupe_of": None})
    try:
        result = run_pipeline(payload, top_k=top_k)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    result["recommendation_source"] = GENERAL_RECOMMENDATION_SOURCE
    result["shortlist_size"] = top_k
    with db.connect() as connection:
        cursor = connection.execute("""INSERT INTO bugs
            (product,component,severity,priority,title,description,created_at,resolved_at,status,resolution,assignee,dupe_of)
            VALUES (:product,:component,:severity,:priority,:title,:description,:created_at,:resolved_at,:status,:resolution,:assignee,:dupe_of)""", payload)
        bug_id = int(cursor.lastrowid)
        for item in result["recommendations"]:
            item["recommendation_source"] = GENERAL_RECOMMENDATION_SOURCE
            explanation = {"components": item["components"],
                           "recommendation_source": GENERAL_RECOMMENDATION_SOURCE,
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
                           "synthetic_historical_activity": item["synthetic_historical_activity"],
                           "recent_activity_history": item.get("recent_activity_history", {}),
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


def _assignment_state_payload(connection: sqlite3.Connection, bug: Mapping[str, Any]) -> dict[str, Any]:
    """Return the persisted single-assignee view while retaining legacy rows."""
    bug_data = dict(bug)
    bug_id = int(bug_data["bug_id"])
    rows = connection.execute(
        "SELECT developer_id,state FROM bug_assignments WHERE bug_id=? ORDER BY created_at,developer_id",
        (bug_id,),
    ).fetchall()
    task = connection.execute(
        "SELECT developer_id,status,assigned_at,deadline_at FROM active_tasks WHERE bug_id=?",
        (bug_id,),
    ).fetchone()
    permission = connection.execute(
        "SELECT developer_ids_json,state FROM assignment_permissions WHERE bug_id=?",
        (bug_id,),
    ).fetchone()
    legacy_ids = list(dict.fromkeys(row["developer_id"] for row in rows if row["state"] == "assigned"))

    assignee_id = bug_data.get("assignee") or (task["developer_id"] if task else None)
    if not assignee_id and len(legacy_ids) == 1:
        assignee_id = legacy_ids[0]
    acceptance_actor = connection.execute(
        "SELECT actor_user_id,actor_is_admin FROM assignment_history "
        "WHERE bug_id=? AND event='accepted' AND new_developer_id=? "
        "ORDER BY occurred_at DESC,history_id DESC LIMIT 1",
        (bug_id, assignee_id),
    ).fetchone() if assignee_id else None
    developer = connection.execute(
        "SELECT name FROM developers WHERE developer_id=?", (assignee_id,)
    ).fetchone() if assignee_id else None
    mapped_account = connection.execute(
        "SELECT u.name FROM account_developer_mappings m JOIN auth_users u USING(user_id) "
        "WHERE m.developer_id=? ORDER BY m.created_at LIMIT 1", (assignee_id,)
    ).fetchone() if assignee_id else None
    assignee_name = (
        developer["name"] if developer and developer["name"]
        else mapped_account["name"] if mapped_account and mapped_account["name"]
        else assignee_id
    )
    closed_status = str(bug_data.get("status") or "").upper() in {"CLOSED", "RESOLVED", "VERIFIED"}
    has_assignment = bool(assignee_id or task or legacy_ids)
    closed = closed_status or has_assignment
    return {
        "assigned_developer_ids": [assignee_id] if assignee_id else [],
        "permission_state": permission["state"] if permission else ("single_assignment" if has_assignment else "not_requested"),
        "pending_developer_ids": json.loads(permission["developer_ids_json"])
        if permission and permission["state"] == "permission_pending" else [],
        "bug_status": bug_data.get("status"),
        "assignee": assignee_id,
        "assignee_name": assignee_name,
        "assigned_developer": {"developer_id": assignee_id, "name": assignee_name}
        if assignee_id else None,
        "active_task": dict(task) if task else None,
        "accepted_by_user_id": acceptance_actor["actor_user_id"] if acceptance_actor else None,
        "accepted_by_admin": bool(acceptance_actor["actor_is_admin"]) if acceptance_actor and acceptance_actor["actor_is_admin"] is not None else None,
        "legacy_assignment_count": len(legacy_ids),
        "closed": closed,
    }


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
        if ("synthetic_historical_activity" not in explanation
                and str(payload.get("product") or "").casefold() != "jdt"):
            explanation["synthetic_historical_activity"] = _historical_activity_snapshot(
                item["developer_id"], payload.get("created_at")
            )
        if ("recent_activity_history" not in explanation
                and str(payload.get("product") or "").casefold() != "jdt"):
            explanation["recent_activity_history"] = _recent_activity_history(
                item["developer_id"], payload.get("created_at")
            )
        item.update(explanation)
        recommendations.append(item)
    with db.connect() as connection:
        assignment_state = _assignment_state_payload(connection, payload)
    return {
        "bug": payload,
        "recommendations": recommendations,
        "assignment_state": assignment_state,
        "recommendation_source": _recommendation_source(recommendations),
        "similar_bugs": similar,
    }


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
        assignment_state = _assignment_state_payload(connection, bug)

    payload = dict(bug)
    recommendations = []
    for row in recs:
        item = dict(row)
        explanation = json.loads(item.pop("explanation_json")) if item.get("explanation_json") else {}
        if "recent_activity_history" not in explanation and str(payload.get("product") or "").casefold() != "jdt":
            explanation["recent_activity_history"] = _recent_activity_history(item["developer_id"], payload.get("created_at"))
        item.update(explanation)
        item["is_demo_data"] = _is_demo_record(item.get("developer_id")) or _is_demo_record(item.get("name"))
        item["record_type"] = "ml_recommendation"
        recommendations.append(item)

    similar = recommendations[0].get("similar_bugs", []) if recommendations else []
    return {
        "bug": payload,
        "recommendations": recommendations,
        "assignment_state": assignment_state,
        "recommendation_source": _recommendation_source(recommendations),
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


def _require_admin_user_id(request: Request) -> int:
    user_id = request.session.get("user_id")
    if not isinstance(user_id, int) or isinstance(user_id, bool):
        raise HTTPException(status_code=401, detail="An authenticated account is required.")
    with db.connect() as connection:
        row = connection.execute("SELECT is_admin FROM auth_users WHERE user_id=?", (user_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Authenticated account no longer exists.")
    if not bool(row["is_admin"]):
        raise HTTPException(
            status_code=403,
            detail="Administrator permission is required. Ask an existing administrator to grant access, or use the documented first-admin bootstrap if none exists.",
        )
    return user_id


@app.get("/api/admin/developer-mappings")
def list_developer_mappings(request: Request):
    _require_admin_user_id(request)
    with db.connect() as connection:
        rows = connection.execute("SELECT m.user_id,u.email,m.developer_id,COALESCE(d.name,u.name,m.developer_id) AS name,m.created_at,m.updated_at FROM account_developer_mappings m JOIN auth_users u USING(user_id) LEFT JOIN developers d USING(developer_id) ORDER BY m.user_id").fetchall()
        accounts = connection.execute(
            "SELECT user_id,name,email,is_verified,is_admin FROM auth_users ORDER BY name,email"
        ).fetchall()
        developers = connection.execute(
            "SELECT developer_id,name,'general' AS source FROM developers ORDER BY name,developer_id"
        ).fetchall()
    developer_items = [dict(row) for row in developers]
    known_ids = {item["developer_id"] for item in developer_items}
    try:
        jdt_ids = load_default_jdt_registry().candidate_developer_ids
    except (FileNotFoundError, JdtRegistryError):
        jdt_ids = ()
    developer_items.extend(
        {"developer_id": developer_id, "name": None, "source": "verified_jdt"}
        for developer_id in jdt_ids if developer_id not in known_ids
    )
    return {
        "items": [dict(row) for row in rows],
        "accounts": [dict(row) for row in accounts],
        "developers": developer_items,
    }


@app.post("/api/admin/accounts/{user_id}/administrator")
def grant_account_administrator(user_id: int, request: Request):
    """Promote an existing verified account; only a persisted administrator may do so."""
    actor_user_id = _require_admin_user_id(request)
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        account = connection.execute(
            "SELECT user_id,is_verified,is_admin FROM auth_users WHERE user_id=?",
            (user_id,),
        ).fetchone()
        if account is None:
            raise HTTPException(status_code=404, detail="Account not found.")
        if not bool(account["is_verified"]):
            raise HTTPException(status_code=409, detail="Only verified accounts can be administrators.")
        already_admin = bool(account["is_admin"])
        if not already_admin:
            connection.execute("UPDATE auth_users SET is_admin=1 WHERE user_id=?", (user_id,))
    logger.info("Administrator %s granted administrator access to account %s.", actor_user_id, user_id)
    return {"user_id": user_id, "is_admin": True, "idempotent": already_admin}


@app.post("/api/admin/developer-mappings")
def set_developer_mapping(payload: DeveloperMappingRequest, request: Request):
    actor = _require_admin_user_id(request)
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("SELECT 1 FROM auth_users WHERE user_id=?", (payload.user_id,)).fetchone() is None:
            raise HTTPException(status_code=404, detail="Account not found.")
        developer_exists = connection.execute(
            "SELECT 1 FROM developers WHERE developer_id=?", (payload.developer_id,)
        ).fetchone() is not None
        if not developer_exists:
            try:
                developer_exists = payload.developer_id in load_default_jdt_registry().candidate_developer_ids
            except (FileNotFoundError, JdtRegistryError):
                developer_exists = False
        if not developer_exists:
            raise HTTPException(status_code=404, detail="Developer not found in a verified directory.")
        current = connection.execute("SELECT developer_id FROM account_developer_mappings WHERE user_id=?", (payload.user_id,)).fetchone()
        if current and current["developer_id"] != payload.developer_id:
            active = connection.execute("SELECT 1 FROM active_tasks WHERE developer_id=? AND status IN ('assigned','in_progress','reopened') LIMIT 1", (current["developer_id"],)).fetchone()
            if active:
                raise HTTPException(status_code=409, detail="Mapping cannot change while the account's developer has active tasks.")
        try:
            connection.execute("INSERT INTO account_developer_mappings(user_id,developer_id,created_at,updated_at) VALUES(?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET developer_id=excluded.developer_id,updated_at=excluded.updated_at", (payload.user_id,payload.developer_id,now,now))
        except sqlite3.IntegrityError as error:
            raise HTTPException(status_code=409, detail="Developer is already mapped to another account.") from error
    return {"user_id": payload.user_id, "developer_id": payload.developer_id, "updated_at": now, "updated_by": actor}


@app.post("/api/assignments/accept")
def accept_recommendation_assignment(payload: RecommendationAssignment, http_request: Request):
    """Atomically assign one authorized developer and close the bug globally."""
    if len(payload.developer_ids) != 1 or len(payload.recommendation_ids) != 1:
        raise HTTPException(status_code=422, detail="A bug can be assigned to exactly one developer.")
    if len(set(payload.developer_ids)) != 1:
        raise HTTPException(status_code=422, detail="Provide one unique developer for the assignment.")
    if payload.approve_multiple:
        raise HTTPException(status_code=422, detail="Multiple-developer assignment is not supported.")
    session_user_id = http_request.session.get("user_id")
    if not isinstance(session_user_id, int) or isinstance(session_user_id, bool):
        raise HTTPException(status_code=401, detail="An authenticated user session is required.")
    requested_developer_id = payload.developer_ids[0]
    recommendation_id = payload.recommendation_ids[0]
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        with db.connect() as connection:
            # BEGIN IMMEDIATE serializes competing Accept requests across sessions.
            connection.execute("BEGIN IMMEDIATE")
            account = connection.execute("SELECT is_admin,is_verified FROM auth_users WHERE user_id=?", (session_user_id,)).fetchone()
            mapping = connection.execute("SELECT developer_id FROM account_developer_mappings WHERE user_id=?", (session_user_id,)).fetchone()
            if account is None:
                raise HTTPException(status_code=401, detail="Authenticated account no longer exists.")
            is_admin_actor = bool(account["is_admin"])
            if not is_admin_actor and not bool(account["is_verified"]):
                raise HTTPException(status_code=403, detail="Your account must be verified before accepting assignments.")
            if not is_admin_actor and mapping is None:
                raise HTTPException(
                    status_code=403,
                    detail="Your account is not mapped to a developer. Ask an administrator to map your account before accepting assignments.",
                )
            if not is_admin_actor and requested_developer_id != mapping["developer_id"]:
                raise HTTPException(
                    status_code=403,
                    detail="You may only accept assignments for your mapped developer identity. Ask an administrator to correct the mapping if it is wrong.",
                )
            bug = connection.execute("SELECT bug_id,product,status,assignee FROM bugs WHERE bug_id=?", (payload.bug_id,)).fetchone()
            if bug is None:
                raise HTTPException(status_code=404, detail="Bug not found.")
            recommendation = connection.execute(
                "SELECT r.rec_id,r.product,r.explanation_json,d.name FROM recommendations r "
                "LEFT JOIN developers d ON d.developer_id=r.developer_id "
                "WHERE r.rec_id=? AND r.bug_id=? AND r.developer_id=?",
                (recommendation_id, payload.bug_id, requested_developer_id),
            ).fetchone()
            if recommendation is None:
                raise HTTPException(status_code=404, detail="Recommendation not found for this bug and developer.")
            task = connection.execute(
                "SELECT developer_id FROM active_tasks WHERE bug_id=?", (payload.bug_id,)
            ).fetchone()
            legacy_rows = connection.execute(
                "SELECT developer_id FROM bug_assignments WHERE bug_id=? AND state='assigned' ORDER BY created_at,developer_id",
                (payload.bug_id,),
            ).fetchall()
            legacy_ids = list(dict.fromkeys(row["developer_id"] for row in legacy_rows))
            current_owner = bug["assignee"] or (task["developer_id"] if task else None)
            if not current_owner and len(legacy_ids) == 1:
                current_owner = legacy_ids[0]
            already_closed = str(bug["status"] or "").upper() in {"CLOSED", "RESOLVED", "VERIFIED"}
            already_assigned = bool(current_owner or task or legacy_ids)
            if already_closed or already_assigned:
                owner_conflict = bool(bug["assignee"] and task and bug["assignee"] != task["developer_id"])
                if current_owner == requested_developer_id and not owner_conflict:
                    owner_row = connection.execute(
                        "SELECT name FROM developers WHERE developer_id=?", (current_owner,)
                    ).fetchone()
                    owner_name = owner_row["name"] if owner_row and owner_row["name"] else current_owner
                    connection.execute(
                        "UPDATE bugs SET assignee=?,status='CLOSED' WHERE bug_id=?",
                        (current_owner, payload.bug_id),
                    )
                    acceptance_actor = connection.execute(
                        "SELECT actor_user_id,actor_is_admin FROM assignment_history "
                        "WHERE bug_id=? AND event='accepted' AND new_developer_id=? "
                        "ORDER BY occurred_at DESC,history_id DESC LIMIT 1",
                        (payload.bug_id, current_owner),
                    ).fetchone()
                    return {
                        "assigned": True, "permission_required": False,
                        "permission_state": "single_assignment", "developer_ids": [current_owner],
                        "bug_status": "CLOSED", "closed": True, "assignee": current_owner,
                        "assignee_name": owner_name, "idempotent": True,
                        "accepted_by_user_id": acceptance_actor["actor_user_id"] if acceptance_actor else None,
                        "accepted_by_admin": bool(acceptance_actor["actor_is_admin"]) if acceptance_actor and acceptance_actor["actor_is_admin"] is not None else None,
                    }
                if current_owner:
                    owner_row = connection.execute(
                        "SELECT name FROM developers WHERE developer_id=?", (current_owner,)
                    ).fetchone()
                    owner_name = owner_row["name"] if owner_row and owner_row["name"] else current_owner
                    detail = f"This bug report is already closed and assigned to {owner_name} ({current_owner})."
                else:
                    detail = "This bug report is already closed or has conflicting legacy assignments and cannot be accepted again."
                raise HTTPException(status_code=409, detail=detail)

            developer = connection.execute(
                "SELECT name FROM developers WHERE developer_id=?", (requested_developer_id,)
            ).fetchone()
            recommendation_evidence = json.loads(recommendation["explanation_json"] or "{}")
            is_verified_jdt_candidate = (
                str(bug["product"] or "").casefold() == "jdt"
                and recommendation_evidence.get("recommendation_source") == JDT_RECOMMENDATION_SOURCE
            )
            if developer is None and is_verified_jdt_candidate:
                try:
                    is_verified_jdt_candidate = requested_developer_id in load_default_jdt_registry().candidate_developer_ids
                except (FileNotFoundError, JdtRegistryError):
                    is_verified_jdt_candidate = False
            if developer is None and not is_verified_jdt_candidate:
                raise HTTPException(status_code=404, detail="Developer record not found in a verified directory.")
            mapped_name = connection.execute(
                "SELECT u.name FROM account_developer_mappings m JOIN auth_users u USING(user_id) "
                "WHERE m.developer_id=? ORDER BY m.created_at LIMIT 1", (requested_developer_id,)
            ).fetchone()
            developer_name = (
                developer["name"] if developer and developer["name"]
                else mapped_name["name"] if mapped_name and mapped_name["name"]
                else requested_developer_id
            )

            # The task table's bug_id primary key is the persistent uniqueness
            # constraint. The immediate transaction protects all related writes.
            deadline_days_row = connection.execute(
                "SELECT setting_value FROM workflow_settings WHERE setting_key='default_deadline_days'"
            ).fetchone()
            deadline_days = max(1, min(365, int(deadline_days_row[0]))) if deadline_days_row else 7
            deadline_at = (datetime.now(timezone.utc) + __import__('datetime').timedelta(days=deadline_days)).isoformat().replace('+00:00', 'Z')
            connection.execute(
                "INSERT INTO active_tasks(bug_id,developer_id,assigned_at,deadline_at,status,updated_at) VALUES(?,?,?,?,?,?)",
                (payload.bug_id, requested_developer_id, now, deadline_at, 'assigned', now),
            )
            connection.execute(
                "INSERT INTO bug_assignments (bug_id,developer_id,recommendation_id,state,created_at) VALUES (?,?,?,?,?) "
                "ON CONFLICT(bug_id,developer_id) DO UPDATE SET recommendation_id=excluded.recommendation_id,state='assigned',created_at=excluded.created_at",
                (payload.bug_id, requested_developer_id, recommendation_id, "assigned", now),
            )
            accepted_feedback = connection.execute(
                "SELECT 1 FROM feedback WHERE recommendation_id=? AND developer_id=? AND action='accepted' LIMIT 1",
                (recommendation_id, requested_developer_id),
            ).fetchone()
            if accepted_feedback is None:
                connection.execute(
                    "INSERT INTO feedback (recommendation_id,developer_id,action,created_at) VALUES (?,?,?,?)",
                    (recommendation_id, requested_developer_id, "accepted", now),
                )
            connection.execute(
                "INSERT INTO assignment_history(bug_id,event,actor_user_id,previous_developer_id,new_developer_id,occurred_at,reason,actor_is_admin) VALUES(?,?,?,?,?,?,?,?)",
                (payload.bug_id, 'accepted', session_user_id, None, requested_developer_id, now,
                 'accepted_by_administrator' if is_admin_actor else '', int(is_admin_actor)),
            )
            recipient = connection.execute(
                "SELECT user_id FROM account_developer_mappings WHERE developer_id=?",
                (requested_developer_id,),
            ).fetchone()
            if recipient:
                connection.execute(
                    "INSERT OR IGNORE INTO task_notifications(user_id,bug_id,event_key,event,message,created_at) VALUES(?,?,?,?,?,?)",
                    (recipient['user_id'], payload.bug_id, f"assigned:{payload.bug_id}:{now}", 'assigned', 'A bug was assigned to you.', now),
                )
            connection.execute(
                "UPDATE bugs SET assignee=?,status='CLOSED' WHERE bug_id=?",
                (requested_developer_id, payload.bug_id),
            )
    except sqlite3.Error as error:
        raise HTTPException(status_code=503, detail="Assignment could not be persisted.") from error
    return {
        "assigned": True, "permission_required": False,
        "permission_state": "single_assignment", "developer_ids": [requested_developer_id],
        "bug_status": "CLOSED", "closed": True, "assignee": requested_developer_id,
        "assignee_name": developer_name, "idempotent": False, "created_at": now,
        "accepted_by_user_id": session_user_id, "accepted_by_admin": is_admin_actor,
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


@app.get("/evaluation", include_in_schema=False)
@app.get("/evaluation/", include_in_schema=False)
@app.get("/settings/scoring", include_in_schema=False)
@app.get("/settings/scoring/", include_in_schema=False)
def spa_shell_page():
    """Serve the compiled React shell for direct loads of client-side routes."""
    index_path = Path(__file__).resolve().parents[2] / "frontend" / "dist" / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=503, detail="Frontend build is unavailable; run the Vite production build.")
    return FileResponse(index_path, media_type="text/html")


_frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")
