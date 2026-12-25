from types import SimpleNamespace

import pytest
import requests

from src.app import db, jdt_workload, main
from tests.app.test_api import ASGITestClient


ROSTER = ("alice@example.test", "bob@example.test")


class FakeResponse:
    def __init__(
        self, payload=None, *, status_code=200, invalid_json=False,
        content_type="application/json",
    ):
        self.payload = payload
        self.status_code = status_code
        self.invalid_json = invalid_json
        self.headers = {"Content-Type": content_type}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def json(self):
        if self.invalid_json:
            raise ValueError("not JSON")
        return self.payload


@pytest.fixture
def isolated_workload_cache(monkeypatch):
    monkeypatch.setattr(
        jdt_workload,
        "load_default_jdt_registry",
        lambda: SimpleNamespace(candidate_developer_ids=ROSTER),
    )
    monkeypatch.setattr(jdt_workload, "_cached_snapshot", None)
    monkeypatch.setattr(jdt_workload, "_cache_expires_at", 0.0)


def _bug(
    bug_id,
    email,
    *,
    status="IN_PROGRESS",
    resolution="",
    is_open=True,
    real_name="Unrelated Display Name",
    last_change_time=None,
):
    bug = {
        "id": bug_id,
        "product": "JDT",
        "assigned_to": email,
        "assigned_to_detail": {"email": email, "real_name": real_name},
        "status": status,
        "resolution": resolution,
        "is_open": is_open,
    }
    if last_change_time is not None:
        bug["last_change_time"] = last_change_time
    return bug


def _bugzilla_response(url, params, *, bugs=None, users=None, product=True):
    endpoint = url.rsplit("/", 1)[-1]
    if endpoint == "JDT":
        return FakeResponse(
            {"products": [{"name": "JDT"}] if product else []}
        )
    if endpoint == "user":
        return FakeResponse({"users": users or []})
    if endpoint == "bug":
        query = dict(params)
        offset = int(query.get("offset", 0))
        limit = int(query.get("limit", jdt_workload.BUG_PAGE_SIZE))
        return FakeResponse(
            {"faults": [], "bugs": (bugs or [])[offset : offset + limit]}
        )
    raise AssertionError("Unexpected Bugzilla REST endpoint.")


def _valid_users():
    return [
        {"name": "alice@example.test", "email": "alice@example.test"},
        {"name": "bob@example.test", "email": "bob@example.test"},
    ]


def test_counts_only_open_jdt_bugs_and_matches_by_email(
    isolated_workload_cache,
    monkeypatch,
):
    bugs = [
        _bug(1, "alice@example.test", real_name="Bob Example"),
        _bug(
            2,
            "alice@example.test",
            status="RESOLVED",
            resolution="FIXED",
            is_open=False,
        ),
        _bug(
            3,
            "alice@example.test",
            status="RESOLVED",
            resolution="DUPLICATE",
            is_open=True,
        ),
        _bug(4, "bob@example.test", real_name="Alice Example"),
    ]
    monkeypatch.setattr(
        jdt_workload.requests,
        "get",
        lambda url, params, **kwargs: _bugzilla_response(
            url,
            params,
            bugs=bugs,
            users=_valid_users(),
        ),
    )

    result = jdt_workload.get_jdt_workload()

    by_email = {item["developer_id"]: item for item in result["items"]}
    assert result["verification_status"] == "verified"
    assert result["source"] == jdt_workload.WORKLOAD_SOURCE
    assert result["last_checked_at"]
    assert by_email["alice@example.test"]["open_bug_count"] == 1
    assert by_email["bob@example.test"]["open_bug_count"] == 1
    assert by_email["alice@example.test"]["status"] == "Low"
    assert all(item["last_updated"] for item in result["items"])
    assert all(item["last_verified_activity_at"] is None for item in result["items"])
    assert all(item["recent_activity_status"] == "unavailable" for item in result["items"])


def test_latest_assigned_bug_update_uses_latest_timestamp_for_exact_verified_roster_email(
    isolated_workload_cache,
    monkeypatch,
):
    bugs = [
        _bug(11, "alice@example.test", last_change_time="2025-03-01T08:00:00-05:00"),
        _bug(12, "alice@example.test", last_change_time="2025-03-03T12:30:00Z"),
        _bug(13, "bob@example.test", last_change_time="2025-02-28T10:00:00Z"),
    ]
    monkeypatch.setattr(
        jdt_workload.requests,
        "get",
        lambda url, params, **kwargs: _bugzilla_response(
            url, params, bugs=bugs, users=_valid_users(),
        ),
    )

    result = jdt_workload.get_jdt_workload()
    items = {item["developer_id"]: item for item in result["items"]}

    assert items["alice@example.test"]["last_verified_activity_at"] == "2025-03-03T12:30:00Z"
    assert items["alice@example.test"]["recent_activity_status"] == "verified"
    assert items["alice@example.test"]["activity_source"] == "Eclipse Bugzilla last_change_time"
    assert "not personal activity" in items["alice@example.test"]["recent_activity_explanation"]
    assert items["bob@example.test"]["last_verified_activity_at"] == "2025-02-28T10:00:00Z"


def test_missing_or_invalid_bug_update_timestamp_remains_unavailable(
    isolated_workload_cache,
    monkeypatch,
):
    bugs = [
        _bug(21, "alice@example.test"),
        _bug(22, "bob@example.test", last_change_time="not-a-timestamp"),
    ]
    monkeypatch.setattr(
        jdt_workload.requests,
        "get",
        lambda url, params, **kwargs: _bugzilla_response(
            url, params, bugs=bugs, users=_valid_users(),
        ),
    )

    result = jdt_workload.get_jdt_workload()

    assert all(item["status"] == "Low" for item in result["items"])
    assert all(item["open_bug_count"] == 1 for item in result["items"])
    assert all(item["last_verified_activity_at"] is None for item in result["items"])
    assert all(item["recent_activity_status"] == "unavailable" for item in result["items"])
    assert all("last_change_time" in item["recent_activity_explanation"] for item in result["items"])


def test_workload_status_thresholds_are_explicit():
    assert jdt_workload._workload_status(0) == "Low"
    assert jdt_workload._workload_status(4) == "Low"
    assert jdt_workload._workload_status(5) == "Medium"
    assert jdt_workload._workload_status(9) == "Medium"
    assert jdt_workload._workload_status(10) == "High"


def test_cache_avoids_repeated_requests_and_refresh_bypasses_cache(
    isolated_workload_cache,
    monkeypatch,
):
    calls = []

    def fake_get(url, params, **kwargs):
        calls.append(url)
        return _bugzilla_response(
            url,
            params,
            users=_valid_users(),
        )

    monkeypatch.setattr(jdt_workload.requests, "get", fake_get)

    first = jdt_workload.get_jdt_workload()
    cached = jdt_workload.get_jdt_workload()
    refreshed = jdt_workload.get_jdt_workload(force_refresh=True)

    assert first == cached
    assert refreshed["last_updated"]
    assert len(calls) == 6


@pytest.mark.parametrize(
    ("status_code", "invalid_json", "expected_text"),
    [
        (429, False, "rate-limited"),
        (404, False, "HTTP 404"),
        (200, True, "invalid JSON"),
    ],
)
def test_api_failure_returns_unavailable_without_zero_counts(
    isolated_workload_cache,
    monkeypatch,
    status_code,
    invalid_json,
    expected_text,
):
    monkeypatch.setattr(
        jdt_workload.requests,
        "get",
        lambda *_args, **_kwargs: FakeResponse(
            status_code=status_code,
            invalid_json=invalid_json,
        ),
    )

    result = jdt_workload.get_jdt_workload()

    assert result["verification_status"] == "unverified"
    assert result["source"] == jdt_workload.WORKLOAD_SOURCE
    assert result["last_updated"] is None
    assert all(item["status"] == "Unavailable" for item in result["items"])
    assert all(item["open_bug_count"] is None for item in result["items"])
    assert all(item["last_verified_activity_at"] is None for item in result["items"])
    assert all(item["recent_activity_status"] == "unavailable" for item in result["items"])
    assert expected_text in result["items"][0]["explanation"]


def test_network_error_returns_unavailable_without_zero_counts(
    isolated_workload_cache,
    monkeypatch,
):
    def fail_request(*_args, **_kwargs):
        raise requests.ConnectionError("network unavailable")

    monkeypatch.setattr(jdt_workload.requests, "get", fail_request)

    result = jdt_workload.get_jdt_workload()

    assert result["verification_status"] == "unverified"
    assert all(item["status"] == "Unavailable" for item in result["items"])
    assert all(item["open_bug_count"] is None for item in result["items"])
    assert all(item["last_verified_activity_at"] is None for item in result["items"])
    assert all(item["recent_activity_status"] == "unavailable" for item in result["items"])
    assert "Could not connect to the live Eclipse Bugzilla REST API" in result["items"][0]["explanation"]
    assert "retry Refresh" in result["items"][0]["explanation"]


def test_html_shutdown_or_gateway_response_is_actionable_not_zero(
    isolated_workload_cache,
    monkeypatch,
):
    monkeypatch.setattr(
        jdt_workload.requests,
        "get",
        lambda *_args, **_kwargs: FakeResponse(
            status_code=503,
            invalid_json=True,
            content_type="text/html; charset=utf-8",
        ),
    )

    result = jdt_workload.get_jdt_workload()

    assert result["verification_status"] == "unverified"
    assert all(item["open_bug_count"] is None for item in result["items"])
    explanation = result["items"][0]["explanation"]
    assert "HTTP 503 (text/html)" in explanation
    assert "retry Refresh" in explanation
    assert "static archive is not current workload data" in explanation


def test_success_status_with_html_body_is_rejected_with_content_type(
    isolated_workload_cache,
    monkeypatch,
):
    monkeypatch.setattr(
        jdt_workload.requests,
        "get",
        lambda *_args, **_kwargs: FakeResponse(
            status_code=200,
            invalid_json=True,
            content_type="text/html; charset=utf-8",
        ),
    )

    result = jdt_workload.get_jdt_workload()

    assert result["verification_status"] == "unverified"
    assert all(item["open_bug_count"] is None for item in result["items"])
    explanation = result["items"][0]["explanation"]
    assert "HTTP 200 with text/html, not JSON" in explanation
    assert "retry Refresh" in explanation


def test_pagination_continues_until_empty_and_uses_documented_search_fields(
    isolated_workload_cache,
    monkeypatch,
):
    monkeypatch.setattr(jdt_workload, "BUG_PAGE_SIZE", 2)
    pages = {
        0: [_bug(1, "alice@example.test"), _bug(2, "alice@example.test")],
        2: [_bug(3, "alice@example.test")],
        3: [],
    }
    bug_calls = []

    def fake_get(url, params, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        if endpoint != "bug":
            return _bugzilla_response(url, params, users=_valid_users())
        query = dict(params)
        bug_calls.append((query, params))
        return FakeResponse({"faults": [], "bugs": pages[int(query["offset"])]})

    monkeypatch.setattr(jdt_workload.requests, "get", fake_get)

    result = jdt_workload.get_jdt_workload()

    alice = next(item for item in result["items"] if item["developer_id"] == "alice@example.test")
    assert alice["open_bug_count"] == 3
    assert [int(call[0]["offset"]) for call in bug_calls] == [0, 2, 3]
    query = bug_calls[0][0]
    params = bug_calls[0][1]
    assert query["product"] == "JDT"
    assert {
        value for name, value in params if name == "assigned_to"
    } == set(ROSTER)
    assert query["resolution"] == ""
    assert "is_open" not in query
    assert any(
        name == "include_fields" and "is_open" in str(value)
        for name, value in params
    )
    assert any(
        name == "include_fields" and "last_change_time" in str(value)
        for name, value in params
    )


def test_bug_search_404_returns_unavailable_without_zero_counts(
    isolated_workload_cache,
    monkeypatch,
):
    urls = []

    def fake_get(url, params, **kwargs):
        urls.append(url)
        endpoint = url.rsplit("/", 1)[-1]
        if endpoint == "JDT":
            return FakeResponse({"products": [{"name": "JDT"}]})
        if endpoint == "user":
            return FakeResponse({"users": _valid_users()})
        return FakeResponse(status_code=404)

    monkeypatch.setattr(jdt_workload.requests, "get", fake_get)

    result = jdt_workload.get_jdt_workload()

    assert urls[-1] == f"{jdt_workload.BUGZILLA_REST_URL}/bug"
    assert result["verification_status"] == "unverified"
    assert all(item["status"] == "Unavailable" for item in result["items"])
    assert all(item["open_bug_count"] is None for item in result["items"])
    assert "HTTP 404" in result["items"][0]["explanation"]


def test_wrong_product_response_is_unavailable_not_zero(
    isolated_workload_cache,
    monkeypatch,
):
    wrong_product_bug = _bug(1, "alice@example.test")
    wrong_product_bug["product"] = "Platform"
    monkeypatch.setattr(
        jdt_workload.requests,
        "get",
        lambda url, params, **kwargs: _bugzilla_response(
            url,
            params,
            bugs=[wrong_product_bug],
            users=_valid_users(),
        ),
    )

    result = jdt_workload.get_jdt_workload()

    assert result["verification_status"] == "unverified"
    assert all(item["status"] == "Unavailable" for item in result["items"])
    assert all(item["open_bug_count"] is None for item in result["items"])
    assert "outside the requested JDT product" in result["items"][0]["explanation"]


def test_unmatched_developer_is_unavailable_not_zero(
    isolated_workload_cache,
    monkeypatch,
):
    monkeypatch.setattr(
        jdt_workload.requests,
        "get",
        lambda url, params, **kwargs: _bugzilla_response(
            url,
            params,
            users=[{"name": "alice@example.test"}],
            bugs=[_bug(1, "alice@example.test")],
        ),
    )

    result = jdt_workload.get_jdt_workload()

    by_email = {item["developer_id"]: item for item in result["items"]}
    assert result["verification_status"] == "partial"
    assert by_email["alice@example.test"]["open_bug_count"] == 1
    assert by_email["bob@example.test"]["status"] == "Unavailable"
    assert by_email["bob@example.test"]["open_bug_count"] is None
    assert "could not be matched" in by_email["bob@example.test"]["explanation"]


def test_workload_api_exposes_snapshot_and_refresh(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "jdt-workload-api.sqlite")
    db.init_db()
    with db.connect() as connection:
        connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,?,?,?)",
            ("Test Admin", main.LOGIN_ACCOUNT_EMAIL.strip().casefold(), main._hash_password("TestOnly!Password42"), 1, 1, "test"),
        )
    calls = []
    snapshot = {
        "verification_status": "unverified",
        "last_checked_at": "2026-12-09T00:00:00Z",
        "last_updated": None,
        "items": [],
    }

    def fake_get_workload(*, force_refresh=False):
        calls.append(force_refresh)
        return snapshot

    monkeypatch.setattr(main.jdt_workload, "get_jdt_workload", fake_get_workload)
    with ASGITestClient(main.app) as client:
        regular = client.get("/api/jdt/workload")
        refreshed = client.post("/api/jdt/workload/refresh")

    assert regular.status_code == refreshed.status_code == 200
    assert regular.json()["verification_status"] == "unverified"
    assert calls == [False, True]


def test_workload_api_requires_authentication():
    with ASGITestClient(main.app, authenticated=False) as client:
        response = client.get("/api/jdt/workload")

    assert response.status_code == 401
