from src.app import main
from tests.app.test_api import ASGITestClient


def test_login_page_has_labeled_email_and_password_fields():
    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.get("/login")
    assert response.status_code == 200
    assert 'for="login-email"' in response.text
    assert 'name="email"' in response.text
    assert 'for="login-password"' in response.text
    assert 'name="password"' in response.text


def test_unauthenticated_page_redirects_to_login():
    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.get("/")
    assert response.status_code == 302
    assert response.headers["location"] == "/login?next=%2F"


def test_unauthenticated_api_returns_json_401():
    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.get("/api/overview")
        current_user = client.get("/api/auth/me")
        health_response = client.get("/api/health")
        openapi_response = client.get("/openapi.json")
        docs_response = client.get("/docs")
    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}
    assert current_user.status_code == 401
    assert health_response.status_code == 401
    assert health_response.json() == {"detail": "Not authenticated"}
    assert openapi_response.status_code == 401
    assert docs_response.status_code == 302
    assert docs_response.headers["location"] == "/login?next=%2Fdocs"


def test_correct_login_sets_session_and_unlocks_api(tmp_path, monkeypatch):
    from src.app import db

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "auth-overview.db")
    db.init_db()
    with ASGITestClient(main.app, authenticated=False) as client:
        login_response = client.post("/login", json={
            "email": main.LOGIN_ACCOUNT_EMAIL,
            "password": "TestOnly!Password42",
        })
        overview_response = client.get("/api/overview")

    assert login_response.status_code == 200
    assert login_response.json()["next"] == "/"
    assert "devmatch_session=" in login_response.headers["set-cookie"]
    assert "httponly" in login_response.headers["set-cookie"].lower()
    assert "samesite=lax" in login_response.headers["set-cookie"].lower()
    assert "secure" in login_response.headers["set-cookie"].lower()
    assert overview_response.status_code == 200


def test_current_user_endpoint_returns_only_the_authenticated_account_identity(tmp_path, monkeypatch):
    from src.app import db

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "current-user.db")
    db.init_db()
    email = main.LOGIN_ACCOUNT_EMAIL.strip().casefold()
    with db.connect() as connection:
        connection.execute(
            "INSERT INTO auth_users (name,email,password_hash,is_verified,is_admin,created_at) "
            "VALUES (?,?,?,1,1,'2025-01-01T00:00:00Z')",
            ("Account Display Name", email, main._hash_password("TestOnly!Password42")),
        )

    with ASGITestClient(main.app, authenticated=False) as client:
        login_response = client.post("/login", json={
            "email": email, "password": "TestOnly!Password42",
        })
        response = client.get("/api/auth/me")

    assert login_response.status_code == 200
    assert response.status_code == 200
    assert response.json() == {
        "user_id": 1,
        "name": "Account Display Name",
        "email": email,
        "is_verified": True,
        "is_admin": True,
        "developer_id": None,
    }


def test_current_user_rejects_legacy_session_without_account_identity(monkeypatch):
    from fastapi import HTTPException
    from starlette.requests import Request

    monkeypatch.setattr(main, "_auth_environment_is_configured", lambda: True)
    request = Request({
        "type": "http",
        "method": "GET",
        "path": "/api/auth/me",
        "headers": [],
        "session": {"authenticated": True},
    })

    try:
        main.authenticated_user(request)
    except HTTPException as error:
        assert error.status_code == 401
        assert error.detail == "Please sign in again to identify your account."
    else:
        raise AssertionError("An identity-less session must not receive a placeholder account.")


def test_wrong_password_uses_generic_error_and_sets_no_session():
    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.post("/login", json={
            "email": main.LOGIN_ACCOUNT_EMAIL,
            "password": "incorrect",
        })
    assert response.status_code == 401
    assert response.json() == {"detail": "Email or password is incorrect."}
    assert client.session_cookie is None


def test_five_failed_attempts_trigger_lockout():
    with ASGITestClient(main.app, authenticated=False) as client:
        for _ in range(5):
            response = client.post("/login", json={"email": "wrong@example.test", "password": "wrong"})
            assert response.status_code == 401
            assert response.json()["detail"] == "Email or password is incorrect."
        locked = client.post("/login", json={
            "email": main.LOGIN_ACCOUNT_EMAIL,
            "password": "TestOnly!Password42",
        })
    assert locked.status_code == 429
    assert locked.json() == {"detail": "Too many attempts. Try again later."}


def test_logout_clears_session():
    with ASGITestClient(main.app) as client:
        assert client.get("/api/overview").status_code == 200
        response = client.post("/logout")
        overview_response = client.get("/api/overview")
    assert response.status_code == 303
    assert response.headers["location"] == "/login"
    assert overview_response.status_code == 401


def test_missing_auth_environment_displays_setup_message_and_refuses_login(monkeypatch):
    monkeypatch.delenv("DEVMATCH_ADMIN_PASSWORD_HASH")
    monkeypatch.delenv("DEVMATCH_SESSION_SECRET")
    with ASGITestClient(main.app, authenticated=False) as client:
        page = client.get("/login")
        response = client.post("/login", json={
            "email": main.LOGIN_ACCOUNT_EMAIL,
            "password": "TestOnly!Password42",
        })
        api_response = client.get("/api/overview")
    assert page.status_code == 200
    assert main.AUTH_CONFIGURATION_MESSAGE in page.text
    assert response.status_code == 503
    assert response.json()["detail"] == main.AUTH_CONFIGURATION_MESSAGE
    assert client.session_cookie is None
    assert api_response.status_code == 401


def test_login_rejects_external_next_parameter():
    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.post("/login", json={
            "email": main.LOGIN_ACCOUNT_EMAIL,
            "password": "TestOnly!Password42",
            "next": "https://evil.example",
        })
    assert response.status_code == 200
    assert response.json()["next"] == "/"


def test_registration_and_new_account_login_without_email_service_or_admin_hash(monkeypatch):
    monkeypatch.delenv("DEVMATCH_ADMIN_PASSWORD_HASH", raising=False)
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    monkeypatch.delenv("DEVMATCH_PUBLIC_BASE_URL", raising=False)
    with ASGITestClient(main.app, authenticated=False) as client:
        reg = client.post("/api/auth/register", json={
            "name": "New Developer",
            "email": "new-dev@example.test",
            "password": "StrongPassword!42",
            "confirm_password": "StrongPassword!42",
        })
        login_res = client.post(
            "/login",
            json={
                "email": "new-dev@example.test",
                "password": "StrongPassword!42",
                "next": "/",
            },
            headers={"host": "127.0.0.1:8000"},
        )
        root_page = client.get("/")
        overview = client.get("/api/overview")
        dashboard = client.get("/api/dashboard")

    assert reg.status_code == 202
    assert reg.json()["verification_required"] is False
    assert reg.json()["verification_email_sent"] is False
    assert login_res.status_code == 200
    assert login_res.json()["next"] == "/"
    cookie_header = login_res.headers["set-cookie"].lower()
    assert "httponly" in cookie_header
    assert "samesite=lax" in cookie_header
    assert "secure" not in cookie_header
    assert root_page.status_code == 200
    assert overview.status_code == 200
    assert dashboard.status_code == 200
    with main.db.connect() as connection:
        row = connection.execute(
            "SELECT is_verified, is_admin, password_hash FROM auth_users WHERE email = ?",
            ("new-dev@example.test",),
        ).fetchone()
    assert row is not None
    assert row["is_verified"] == 0
    assert row["is_admin"] == 0
    assert row["password_hash"].startswith("pbkdf2_sha256$")


def test_existing_verified_and_unverified_accounts_can_login_and_logout():
    from src.app import db

    with db.connect() as connection:
        connection.executemany(
            "INSERT INTO auth_users (name, email, password_hash, is_verified, is_admin, created_at) "
            "VALUES (?, ?, ?, ?, 0, ?)",
            [
                ("Verified User", "verified@example.test", main._hash_password("ExistingPass!123"), 1, "2025-01-01T00:00:00Z"),
                ("Unverified User", "unverified@example.test", main._hash_password("PendingPass!123"), 0, "2025-01-02T00:00:00Z"),
            ],
        )

    for email, password in (
        ("verified@example.test", "ExistingPass!123"),
        ("unverified@example.test", "PendingPass!123"),
    ):
        with ASGITestClient(main.app, authenticated=False) as client:
            login_res = client.post("/login", json={"email": email, "password": password})
            assert login_res.status_code == 200
            assert client.get("/api/overview").status_code == 200
            logout_res = client.post("/logout")
            assert logout_res.status_code == 303
            assert logout_res.headers["location"] == "/login"
            assert client.get("/api/overview").status_code == 401
            assert client.get("/").status_code == 302


def test_login_prevents_login_and_logout_redirect_loops():
    with ASGITestClient(main.app, authenticated=False) as client:
        login_loop = client.post("/login", json={
            "email": main.LOGIN_ACCOUNT_EMAIL,
            "password": "TestOnly!Password42",
            "next": "/login?next=%2F",
        })
        logout_loop = client.post("/login", json={
            "email": main.LOGIN_ACCOUNT_EMAIL,
            "password": "TestOnly!Password42",
            "next": "/logout",
        })
        unauth_logout = client.post("/logout")

    assert login_loop.status_code == 200
    assert login_loop.json()["next"] == "/"
    assert logout_loop.status_code == 200
    assert logout_loop.json()["next"] == "/"
    assert unauth_logout.status_code == 303
    assert unauth_logout.headers["location"] == "/login"


def test_session_cookie_uses_secure_flag_on_https_and_production_hosts():
    with ASGITestClient(main.app, authenticated=False) as client:
        prod = client.post(
            "/login",
            json={"email": main.LOGIN_ACCOUNT_EMAIL, "password": "TestOnly!Password42"},
            headers={"host": "devmatch.example.com", "x-forwarded-proto": "https"},
        )
        local_http = client.post(
            "/login",
            json={"email": main.LOGIN_ACCOUNT_EMAIL, "password": "TestOnly!Password42"},
            headers={"host": "localhost:5173"},
        )
    assert "secure" in prod.headers["set-cookie"].lower()
    assert "secure" not in local_http.headers["set-cookie"].lower()


def test_spa_routes_load_when_authenticated():
    with ASGITestClient(main.app) as client:
        for path in ("/", "/evaluation", "/settings/scoring"):
            response = client.get(path)
            assert response.status_code == 200
