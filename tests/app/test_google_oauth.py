from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from google.oauth2 import id_token as google_id_token

from src.app import db, main
from tests.app.test_api import ASGITestClient


GOOGLE_CLIENT_ID = "test-client-id.apps.googleusercontent.com"
GOOGLE_CLIENT_SECRET = "test-only-google-client-secret"
GOOGLE_REDIRECT_URI = "http://127.0.0.1:8000/auth/google/callback"


@pytest.fixture
def google_oauth_config(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", GOOGLE_CLIENT_ID)
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", GOOGLE_CLIENT_SECRET)
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", GOOGLE_REDIRECT_URI)


def begin_google_flow(client):
    response = client.request(
        "GET",
        "/auth/google/login",
        headers={"referer": "http://127.0.0.1:5173/login"},
    )
    assert response.status_code == 302
    return response, parse_qs(urlsplit(response.headers["location"]).query)


def callback(client, state, **query):
    params = {"state": state, **query}
    encoded = "&".join(f"{key}={value}" for key, value in params.items())
    return client.get(f"{main.GOOGLE_CALLBACK_PATH}?{encoded}")


def valid_claims(id_token, client_id, nonce):
    assert id_token == "test-only-id-token"
    assert client_id == GOOGLE_CLIENT_ID
    return {
        "iss": "https://accounts.google.com",
        "aud": client_id,
        "sub": "google-user-subject",
        "email": "google-user@example.test",
        "email_verified": True,
        "name": "Google User",
        "nonce": nonce,
    }


def test_google_login_start_uses_state_nonce_pkce_and_backend_callback(google_oauth_config):
    with ASGITestClient(main.app, authenticated=False) as client:
        response, query = begin_google_flow(client)

    assert response.headers["location"].startswith(main.GOOGLE_AUTHORIZATION_ENDPOINT + "?")
    assert query["client_id"] == [GOOGLE_CLIENT_ID]
    assert query["redirect_uri"] == [GOOGLE_REDIRECT_URI]
    assert query["response_type"] == ["code"]
    assert query["scope"] == ["openid email profile"]
    assert query["code_challenge_method"] == ["S256"]
    assert query["state"] and len(query["state"][0]) >= 32
    assert query["nonce"] and len(query["nonce"][0]) >= 32
    assert query["code_challenge"] and len(query["code_challenge"][0]) == 43
    assert GOOGLE_CLIENT_SECRET not in response.headers["location"]


def test_google_id_token_verifier_uses_google_audience_validation_and_nonce(monkeypatch):
    claims = {"iss": "https://accounts.google.com", "aud": GOOGLE_CLIENT_ID, "nonce": "expected"}
    calls = {}

    def fake_verify(encoded_token, request, audience):
        calls.update({"token": encoded_token, "request": request, "audience": audience})
        return claims

    monkeypatch.setattr(google_id_token, "verify_oauth2_token", fake_verify)

    assert main._verify_google_id_token("signed-id-token", GOOGLE_CLIENT_ID, "expected") is claims
    assert calls["token"] == "signed-id-token"
    assert calls["audience"] == GOOGLE_CLIENT_ID
    assert calls["request"] is not None
    with pytest.raises(ValueError):
        main._verify_google_id_token("signed-id-token", GOOGLE_CLIENT_ID, "wrong")


def test_google_callback_verifies_identity_creates_account_and_sets_session(
    google_oauth_config,
    monkeypatch,
):
    monkeypatch.setattr(main, "_exchange_google_authorization_code", lambda *args: "test-only-id-token")
    monkeypatch.setattr(main, "_verify_google_id_token", valid_claims)
    with ASGITestClient(main.app, authenticated=False) as client:
        _, query = begin_google_flow(client)
        response = callback(client, query["state"][0], code="one-time-code")
        overview = client.get("/api/overview")

    assert response.status_code == 303
    assert response.headers["location"] == "http://127.0.0.1:5173/"
    assert overview.status_code == 200
    with db.connect() as connection:
        account = connection.execute(
            "SELECT name, email, password_hash, is_verified FROM auth_users WHERE email = ?",
            ("google-user@example.test",),
        ).fetchone()
    assert account["name"] == "Google User"
    assert account["is_verified"] == 1
    assert account["password_hash"] != "test-only-id-token"
    assert GOOGLE_CLIENT_SECRET not in response.text


@pytest.mark.parametrize(
    ("claims_override", "error"),
    [
        ({"email_verified": False}, "failed"),
        ({"iss": "https://attacker.example"}, "failed"),
        ({"aud": "another-client"}, "failed"),
        ({"nonce": "wrong-nonce"}, "failed"),
    ],
)
def test_google_callback_rejects_untrusted_identity_claims(
    google_oauth_config,
    monkeypatch,
    claims_override,
    error,
):
    monkeypatch.setattr(main, "_exchange_google_authorization_code", lambda *args: "test-only-id-token")

    def fake_verify(id_token, client_id, nonce):
        claims = {**valid_claims(id_token, client_id, nonce), **claims_override}
        if claims.get("aud") != client_id or claims.get("nonce") != nonce:
            raise ValueError("ID token audience or nonce rejected.")
        return claims

    monkeypatch.setattr(main, "_verify_google_id_token", fake_verify)
    with ASGITestClient(main.app, authenticated=False) as client:
        _, query = begin_google_flow(client)
        response = callback(client, query["state"][0], code="one-time-code")
        protected = client.get("/api/overview")

    assert response.status_code == 303
    assert f"oauth_error={error}" in response.headers["location"]
    assert protected.status_code == 401
    with db.connect() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM auth_users WHERE email = ?",
            ("google-user@example.test",),
        ).fetchone()[0] == 0


def test_google_callback_rejects_invalid_state_and_does_not_exchange_code(
    google_oauth_config,
    monkeypatch,
):
    monkeypatch.setattr(
        main,
        "_exchange_google_authorization_code",
        lambda *args: pytest.fail("Must not exchange a code before checking state."),
    )
    with ASGITestClient(main.app, authenticated=False) as client:
        begin_google_flow(client)
        response = callback(client, "attacker-controlled-state", code="one-time-code")
        protected = client.get("/api/overview")

    assert response.status_code == 303
    assert "oauth_error=failed" in response.headers["location"]
    assert protected.status_code == 401


def test_google_cancelled_flow_returns_safe_friendly_error(google_oauth_config):
    with ASGITestClient(main.app, authenticated=False) as client:
        _, query = begin_google_flow(client)
        response = callback(client, query["state"][0], error="access_denied")

    assert response.status_code == 303
    assert "oauth_error=cancelled" in response.headers["location"]
    assert GOOGLE_CLIENT_SECRET not in response.headers["location"]


def test_google_exchange_failure_does_not_create_session_or_leak_provider_error(
    google_oauth_config,
    monkeypatch,
):
    monkeypatch.setattr(
        main,
        "_exchange_google_authorization_code",
        lambda *args: (_ for _ in ()).throw(requests.RequestException(GOOGLE_CLIENT_SECRET)),
    )
    with ASGITestClient(main.app, authenticated=False) as client:
        _, query = begin_google_flow(client)
        response = callback(client, query["state"][0], code="one-time-code")
        protected = client.get("/api/overview")

    assert response.status_code == 303
    assert "oauth_error=failed" in response.headers["location"]
    assert GOOGLE_CLIENT_SECRET not in response.headers["location"]
    assert protected.status_code == 401


def test_google_login_is_safely_unavailable_without_backend_configuration(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("GOOGLE_REDIRECT_URI", raising=False)
    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.get("/auth/google/login")

    assert response.status_code == 303
    assert "oauth_error=unavailable" in response.headers["location"]
    assert GOOGLE_CLIENT_SECRET not in response.headers["location"]


def test_existing_verified_password_account_is_reused_by_google(
    google_oauth_config,
    monkeypatch,
):
    password_hash = main._hash_password("ExistingPassword!42")
    with db.connect() as connection:
        connection.execute(
            "INSERT INTO auth_users (name, email, password_hash, is_verified, is_admin, created_at) "
            "VALUES (?, ?, ?, 1, 0, ?)",
            ("Existing Name", "google-user@example.test", password_hash, "2025-01-01T00:00:00+00:00"),
        )
    monkeypatch.setattr(main, "_exchange_google_authorization_code", lambda *args: "test-only-id-token")
    monkeypatch.setattr(main, "_verify_google_id_token", valid_claims)

    with ASGITestClient(main.app, authenticated=False) as client:
        _, query = begin_google_flow(client)
        response = callback(client, query["state"][0], code="one-time-code")

    assert response.status_code == 303
    with db.connect() as connection:
        accounts = connection.execute(
            "SELECT user_id, name, password_hash FROM auth_users WHERE email = ?",
            ("google-user@example.test",),
        ).fetchall()
    assert len(accounts) == 1
    assert accounts[0]["name"] == "Existing Name"
    assert accounts[0]["password_hash"] == password_hash


def test_google_login_canonicalizes_localhost_to_callback_host_and_completes_flow(
    google_oauth_config,
    monkeypatch,
):
    monkeypatch.setattr(main, "_exchange_google_authorization_code", lambda *args: "test-only-id-token")
    monkeypatch.setattr(main, "_verify_google_id_token", valid_claims)
    with ASGITestClient(main.app, authenticated=False) as client:
        first_hop = client.request(
            "GET",
            "/auth/google/login?next=%2Fevaluation",
            headers={"host": "localhost:5173", "referer": "http://localhost:5173/login"},
        )
        assert first_hop.status_code == 302
        assert first_hop.headers["location"] == "http://127.0.0.1:8000/auth/google/login?next=%2Fevaluation"

        second_hop = client.request(
            "GET",
            "/auth/google/login?next=%2Fevaluation",
            headers={"host": "127.0.0.1:8000", "referer": "http://localhost:5173/login"},
        )
        assert second_hop.status_code == 302
        query = parse_qs(urlsplit(second_hop.headers["location"]).query)

        cb_response = client.request(
            "GET",
            f"{main.GOOGLE_CALLBACK_PATH}?state={query['state'][0]}&code=one-time-code",
            headers={"host": "127.0.0.1:8000"},
        )
        assert cb_response.status_code == 303
        assert cb_response.headers["location"] == "/evaluation"
        assert client.get("/api/overview").status_code == 200
