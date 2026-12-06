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
        health_response = client.get("/api/health")
        openapi_response = client.get("/openapi.json")
        docs_response = client.get("/docs")
    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}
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
