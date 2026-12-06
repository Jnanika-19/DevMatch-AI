import hashlib

import pytest

from src.app import main


_TEST_PASSWORD = "TestOnly!Password42"
_TEST_ITERATIONS = 200_000
_TEST_SALT = b"devmatch-test-salt"
_TEST_HASH = (
    f"pbkdf2_sha256${_TEST_ITERATIONS}${_TEST_SALT.hex()}$"
    f"{hashlib.pbkdf2_hmac('sha256', _TEST_PASSWORD.encode(), _TEST_SALT, _TEST_ITERATIONS).hex()}"
)


@pytest.fixture(autouse=True)
def configured_test_auth(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVMATCH_ADMIN_PASSWORD_HASH", _TEST_HASH)
    monkeypatch.setenv("DEVMATCH_SESSION_SECRET", "test-only-session-signing-secret")
    monkeypatch.setattr(main.db, "DB_PATH", tmp_path / "app-test.db")
    main.db.init_db()
    main._FAILED_LOGIN_ATTEMPTS.clear()
    main._LOGIN_LOCKOUTS.clear()
    yield
    main._FAILED_LOGIN_ATTEMPTS.clear()
    main._LOGIN_LOCKOUTS.clear()
