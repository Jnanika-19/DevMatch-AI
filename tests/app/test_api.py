import asyncio
import json as jsonlib
from urllib.parse import urlencode, urlsplit

from src.app import db, main


class ASGITestClient:
    """Dependency-free in-process ASGI client used if Starlette's httpx2 is absent."""
    def __init__(self, app, authenticated=True):
        self.app = app
        self.authenticated = authenticated
        self.session_cookie = None
    def __enter__(self):
        if self.authenticated:
            response = self.post("/login", json={
                "email": main.LOGIN_ACCOUNT_EMAIL,
                "password": "TestOnly!Password42",
            })
            if response.status_code != 200:
                raise AssertionError(f"Test client sign-in failed: {response.status_code} {response.text}")
        return self
    def __exit__(self, *args): return False
    def get(self, path): return self.request("GET", path)
    def post(self, path, json=None, headers=None, data=None):
        request_headers = dict(headers or {})
        if data is not None:
            request_headers.setdefault("content-type", "application/x-www-form-urlencoded")
            body = urlencode(data).encode("utf-8")
        else:
            request_headers.setdefault("content-type", "application/json")
            body = jsonlib.dumps(json or {}).encode("utf-8")
        return self.request("POST", path, body, headers=request_headers)
    def request(self, method, url, body=b"", headers=None):
        parsed = urlsplit(url)
        messages = []
        async def receive():
            return {"type":"http.request", "body":body, "more_body":False}
        async def send(message): messages.append(message)
        request_headers = []
        if self.session_cookie:
            request_headers.append((b"cookie", self.session_cookie.encode("latin-1")))
        content_type = next(
            (value for key, value in (headers or {}).items() if key.lower() == "content-type"),
            "application/json",
        )
        request_headers.append((b"content-type", content_type.encode("latin-1")))
        request_headers.extend((key.lower().encode("latin-1"), value.encode("latin-1"))
                               for key, value in (headers or {}).items()
                               if key.lower() != "content-type")
        scope = {"type":"http", "asgi":{"version":"3.0"}, "http_version":"1.1",
                 "method":method, "scheme":"http", "path":parsed.path,
                 "raw_path":parsed.path.encode(), "query_string":parsed.query.encode(),
                 "root_path":"", "headers":request_headers,
                 "server":("testserver",80), "client":("testclient",123)}
        asyncio.run(self.app(scope, receive, send))
        start = next(message for message in messages if message["type"] == "http.response.start")
        response_body = b"".join(message.get("body",b"") for message in messages
                                  if message["type"] == "http.response.body")
        import json as json_module
        class Response:
            def __init__(self):
                self.status_code = start["status"]
                self.text = response_body.decode("utf-8")
                self.headers = {key.decode("latin-1").lower(): value.decode("latin-1")
                                for key, value in start.get("headers", [])}
            def json(self): return json_module.loads(self.text)
        response = Response()
        set_cookie = response.headers.get("set-cookie", "")
        cookie_pair = set_cookie.split(";", 1)[0]
        if cookie_pair.startswith(f"{main.SESSION_COOKIE_NAME}="):
            cookie_value = cookie_pair.split("=", 1)[1]
            self.session_cookie = None if not cookie_value or "max-age=0" in set_cookie.lower() else cookie_pair
        return response


def test_init_db_is_idempotent(tmp_path, monkeypatch):
    target = tmp_path / "idempotent.db"
    db.init_db(target)
    db.init_db(target)
    with db.connect(target) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"bugs", "developers", "developer_component_stats", "workload", "recommendations", "feedback"} <= tables


def test_relative_database_path_is_anchored_to_project_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    assert db._resolve_db_path("data/bugwise.db") == db.PROJECT_ROOT / "data" / "bugwise.db"
    assert db._resolve_db_path(tmp_path / "custom.db") == tmp_path / "custom.db"


def test_all_api_routes_and_stored_recommendation(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "api.db")
    db.init_db()
    with db.connect() as connection:
        connection.execute("INSERT INTO developers VALUES(?,?,?)", ("dev-a", "Alex Morgan", "alex@example.test"))
        connection.execute("INSERT INTO developer_component_stats VALUES(?,?,?,?,?)",
                           ("dev-a", "platform", "ui", 7, "2024-01-01T00:00:00Z"))
        connection.execute("INSERT INTO workload VALUES(?,?)", ("dev-a", 2))

    def fake_pipeline(bug, top_k=5, bug_id=None):
        return {"bug": bug, "created_at": "2025-01-01T00:00:00Z", "similar_bugs": [],
                "recommendations": [{"rank": 1, "developer_id": "dev-a", "name": "Alex Morgan",
                    "final_score": 0.75, "confidence": 0.7, "status": "recommended",
                    "confidence_type": "normalized top-1 minus top-2 score margin; uncalibrated, not probability",
                    "evidence_confidence": 0.65, "cold_start": False,
                    "components": {"expertise":0.8,"similar_bug":0.4,"recency":0.9,"workload":0.8,"ml":0.7},
                    "feature_evidence": {"component_resolved_count":7,"tfidf_sim":0.6},
                    "explanations": [{"text":"Has resolved 7 bugs in this component",
                                      "feature":"component_resolved_count","value":7.0}]}]}

    monkeypatch.setattr(main, "run_pipeline", fake_pipeline)
    with ASGITestClient(main.app) as client:
        response = client.post("/api/bugs", json={"product":"platform","component":"ui",
            "title":"Toolbar state is lost","description":"State resets after switch.",
            "severity":"major","priority":"p1"})
        assert response.status_code == 200, response.text
        bug_id = response.json()["bug"]["bug_id"]
        assert response.json()["recommendations"][0]["developer_id"] == "dev-a"
        assert "not probability" in response.json()["recommendations"][0]["confidence_type"]
        assert client.get("/api/bugs").status_code == 200
        detail = client.get(f"/api/bugs/{bug_id}")
        assert detail.status_code == 200
        assert detail.json()["recommendations"][0]["rank"] == 1
        assert detail.json()["recommendations"][0]["cold_start"] is False
        history = client.get("/api/recommendations").json()
        assert history["items"][0]["confidence_type"] == response.json()["recommendations"][0]["confidence_type"]
        assert client.get("/api/developers").json()["items"][0]["developer_id"] == "dev-a"
        assert client.get("/api/developers/dev-a").json()["component_stats"][0]["resolved_count"] == 7
        dashboard = client.get("/api/dashboard").json()
        assert dashboard["total_bugs"] == 1 and dashboard["recommendation_count"] == 1
        assert client.get("/api/health").status_code == 200


def test_explanations_only_reference_available_features():
    from src.app.explain import explanations
    evidence = {"component_resolved_count": 3, "days_since_last_activity": 30,
                "open_bug_count": 1, "cold_start_flag": 0, "tfidf_sim": 0.3}
    items = explanations(evidence, workload_median=4)
    assert all(item["feature"] in evidence for item in items)
    assert all(item["value"] == evidence[item["feature"]] for item in items)
    assert all(set(item) == {"text", "feature", "value"} for item in items)


def _seed_recommendation_database(path):
    db.init_db(path)
    with db.connect(path) as connection:
        connection.execute("""INSERT INTO bugs
            (bug_id,product,component,title,description,created_at,status)
            VALUES (101,'p','ui','Issue title','Issue description','2025-01-01T00:00:00Z','NEW')""")
        cursor = connection.execute("""INSERT INTO recommendations
            (created_at,bug_id,product,component,title,description,rank,developer_id,
             final_score,confidence,status,explanation_json)
            VALUES ('2025-01-01T00:00:00Z',101,'p','ui','Issue title','Issue description',
                    1,'dev-a',0.8,0.2,'recommended','{"cold_start":false}')""")
        return int(cursor.lastrowid)


def test_feedback_post_and_recommendation_get_aliases(tmp_path, monkeypatch):
    target = tmp_path / "feedback.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    recommendation_id = _seed_recommendation_database(target)
    with ASGITestClient(main.app) as client:
        accepted = client.post("/feedback", json={
            "recommendation_id": recommendation_id, "developer_id": "dev-a", "action": "accepted"
        })
        rejected = client.post("/api/feedback", json={
            "recommendation_id": recommendation_id, "developer_id": "dev-a", "action": "rejected"
        })
        results = client.get("/recommendations/101")
        api_results = client.get("/api/recommendations/101")
        invalid_action = client.post("/feedback", json={
            "recommendation_id": recommendation_id, "developer_id": "dev-a", "action": "skip"
        })

    assert accepted.status_code == rejected.status_code == 200
    assert accepted.json()["action"] == "accepted"
    assert rejected.json()["action"] == "rejected"
    assert accepted.json()["created_at"].endswith("Z")
    assert results.status_code == api_results.status_code == 200
    assert results.json()["recommendations"][0]["rec_id"] == recommendation_id
    assert results.json()["recommendations"][0]["cold_start"] is False
    assert invalid_action.status_code == 422
    with db.connect(target) as connection:
        feedback = connection.execute(
            "SELECT recommendation_id,developer_id,action,created_at FROM feedback ORDER BY feedback_id"
        ).fetchall()
    assert [row["action"] for row in feedback] == ["accepted", "rejected"]
    assert all(row["recommendation_id"] == recommendation_id for row in feedback)


def test_feedback_rejects_unknown_or_mismatched_recommendation(tmp_path, monkeypatch):
    target = tmp_path / "feedback-invalid.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    _seed_recommendation_database(target)
    with ASGITestClient(main.app) as client:
        missing = client.post("/feedback", json={
            "recommendation_id": 999, "developer_id": "dev-a", "action": "accepted"
        })
        mismatch = client.post("/feedback", json={
            "recommendation_id": 1, "developer_id": "another-dev", "action": "rejected"
        })
    assert missing.status_code == mismatch.status_code == 404
    with db.connect(target) as connection:
        assert connection.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 0


def test_feedback_database_failure_returns_service_error(tmp_path, monkeypatch):
    target = tmp_path / "feedback-failure.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    recommendation_id = _seed_recommendation_database(target)

    def fail_connect(*args, **kwargs):
        import sqlite3
        raise sqlite3.OperationalError("temporary database failure")

    with ASGITestClient(main.app) as client:
        monkeypatch.setattr(db, "connect", fail_connect)
        response = client.post("/feedback", json={
            "recommendation_id": recommendation_id, "developer_id": "dev-a", "action": "accepted"
        })
    assert response.status_code == 503
    assert response.json()["detail"] == "Feedback could not be persisted."
