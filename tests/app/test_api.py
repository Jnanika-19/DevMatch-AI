import asyncio
import json as jsonlib
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode, urlsplit

import pytest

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
        request_sent = False
        async def receive():
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type":"http.request", "body":body, "more_body":False}
            return {"type":"http.disconnect"}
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

    pipeline_calls = []

    def fake_pipeline(bug, top_k=5, bug_id=None):
        pipeline_calls.append(bug)
        return {"bug": bug, "created_at": "2025-01-01T00:00:00Z", "similar_bugs": [],
                "recommendations": [{"rank": 1, "developer_id": "dev-a", "name": "Alex Morgan",
                    "final_score": 0.75, "confidence": 0.7, "status": "recommended",
                    "confidence_type": "normalized top-1 minus top-2 score margin; uncalibrated, not probability",
                    "evidence_confidence": 0.65, "cold_start": False,
                    "components": {"expertise":0.8,"similar_bug":0.4,"recency":0.9,"workload":0.8,"ml":0.7},
                    "feature_evidence": {"component_resolved_count":7,"tfidf_sim":0.6},
                    "synthetic_historical_activity": {"last_activity_at":"2024-12-31T00:00:00Z","days_since_activity":1.0},
                    "explanations": [{"text":"Has resolved 7 bugs in this component",
                                      "feature":"component_resolved_count","value":7.0}]}]}

    monkeypatch.setattr(main, "run_pipeline", fake_pipeline)

    def forbidden_jdt_pipeline(*_args, **_kwargs):
        raise AssertionError("A General submission must stay on the General pipeline.")

    monkeypatch.setattr(main, "recommend_jdt", forbidden_jdt_pipeline)
    with ASGITestClient(main.app) as client:
        response = client.post("/api/bugs", json={"product":"platform","component":"ui",
            "title":"Toolbar state is lost","description":"State resets after switch.",
            "severity":"major","priority":"p1"})
        assert response.status_code == 200, response.text
        assert len(pipeline_calls) == 1
        assert response.json()["recommendation_source"] == "general_recommender"
        bug_id = response.json()["bug"]["bug_id"]
        assert response.json()["recommendations"][0]["developer_id"] == "dev-a"
        assert response.json()["recommendations"][0]["recommendation_source"] == "general_recommender"
        assert "not probability" in response.json()["recommendations"][0]["confidence_type"]
        assert client.get("/api/bugs").status_code == 200
        detail = client.get(f"/api/bugs/{bug_id}")
        assert detail.status_code == 200
        assert detail.json()["recommendations"][0]["rank"] == 1
        assert detail.json()["recommendations"][0]["cold_start"] is False
        assert detail.json()["recommendation_source"] == "general_recommender"
        assert detail.json()["recommendations"][0]["synthetic_historical_activity"] == {
            "last_activity_at": "2024-12-31T00:00:00Z", "days_since_activity": 1.0
        }
        with db.connect() as connection:
            stored = connection.execute(
                "SELECT explanation_json FROM recommendations WHERE bug_id=?", (bug_id,)
            ).fetchone()
        stored_explanation = jsonlib.loads(stored["explanation_json"])
        assert stored_explanation["recommendation_source"] == "general_recommender"
        assert stored_explanation["synthetic_historical_activity"] == {
            "last_activity_at": "2024-12-31T00:00:00Z", "days_since_activity": 1.0
        }
        assert client.get(f"/api/recommendations/{bug_id}").json()["recommendation_source"] == "general_recommender"
        history = client.get("/api/recommendations").json()
        assert history["items"][0]["confidence_type"] == response.json()["recommendations"][0]["confidence_type"]
        assert client.get("/api/developers").json()["items"][0]["developer_id"] == "dev-a"
        assert client.get("/api/developers/dev-a").json()["component_stats"][0]["resolved_count"] == 7
        dashboard = client.get("/api/dashboard").json()
        assert dashboard["total_bugs"] == 1 and dashboard["recommendation_count"] == 1
        assert client.get("/api/health").status_code == 200


def test_general_submission_rejects_jdt_without_calling_general_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "reject-jdt-general.db")
    db.init_db()
    pipeline_calls = []

    def unexpected_general_pipeline(*args, **kwargs):
        pipeline_calls.append((args, kwargs))
        raise AssertionError("A JDT report must not enter the General recommender.")

    monkeypatch.setattr(main, "run_pipeline", unexpected_general_pipeline)
    with ASGITestClient(main.app) as client:
        response = client.post("/api/bugs", json={
            "product": "JDT", "component": "Core", "title": "Compiler failure",
            "description": "A JDT report sent to the General endpoint.",
            "severity": "major", "priority": "P2",
        })

    assert response.status_code == 422
    assert "JDT assignment workflow" in response.json()["detail"]
    assert pipeline_calls == []
    with db.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0] == 0


def test_general_submission_accepts_title_description_and_top5_top10_without_fabricated_status(tmp_path, monkeypatch):
    target = tmp_path / "simple-submission.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    db.init_db(target)
    observed_top_k = []

    def fake_pipeline(bug, top_k=5, **_kwargs):
        observed_top_k.append(top_k)
        recommendations = []
        for rank in range(1, 11):
            recommendations.append({
                "rank": rank,
                "developer_id": f"dev-{rank}",
                "name": f"Developer {rank}",
                "final_score": 1.0 - rank / 20,
                "confidence": 0.5,
                "confidence_type": "uncalibrated, not probability",
                "status": "recommended",
                "components": {"expertise": 0.5, "recency": 0.5, "workload": 0.5, "similar_bug": 0.0, "ml": 0.5},
                "feature_evidence": {"component_resolved_count": 0},
                "explanations": [],
                "synthetic_historical_activity": {"last_activity_at": None, "days_since_activity": None},
            })
        return {
            "bug": bug,
            "created_at": bug["created_at"],
            "recommendations": recommendations[:top_k],
            "similar_bugs": [],
        }

    monkeypatch.setattr(main, "run_pipeline", fake_pipeline)
    with ASGITestClient(main.app) as client:
        top5 = client.post("/api/bugs", json={
            "title": "Toolbar freezes during startup",
            "description": "The toolbar stops responding while the application starts.",
        })
        top10 = client.post("/api/bugs?top_k=10", json={
            "title": "Editor loses selection after refresh",
            "description": "The editor selection is cleared after refreshing the view.",
        })

    assert top5.status_code == top10.status_code == 200
    assert observed_top_k == [5, 10]
    assert [item["developer_id"] for item in top5.json()["recommendations"]] == [f"dev-{rank}" for rank in range(1, 6)]
    assert [item["developer_id"] for item in top10.json()["recommendations"]] == [f"dev-{rank}" for rank in range(1, 11)]
    assert top5.json()["bug"]["product"] == "unknown"
    assert top5.json()["bug"]["component"] == "unknown"
    assert top5.json()["bug"]["severity"] == "unknown"
    assert top5.json()["bug"]["priority"] == "unknown"
    assert top5.json()["bug"]["status"] == "NEW"
    assert top5.json()["bug"]["assignee"] is None
    assert top5.json()["bug"]["resolved_at"] is None
    assert top5.json()["bug"]["resolution"] is None
    with db.connect(target) as connection:
        rows = connection.execute(
            "SELECT status,assignee,resolved_at,resolution FROM bugs ORDER BY bug_id"
        ).fetchall()
        saved = connection.execute(
            "SELECT bug_id,rank,developer_id FROM recommendations ORDER BY bug_id,rank"
        ).fetchall()
        assert [tuple(row) for row in rows] == [
            ("NEW", None, None, None), ("NEW", None, None, None)
        ]
        assert len(saved) == 15
        assert [row["rank"] for row in saved if row["bug_id"] == top5.json()["bug"]["bug_id"]] == [1, 2, 3, 4, 5]
        assert [row["rank"] for row in saved if row["bug_id"] == top10.json()["bug"]["bug_id"]] == list(range(1, 11))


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


def _mapped_assignment_clients(path, developers):
    password = "TestOnly!Password42"
    password_hash = main._hash_password(password)
    clients = {}
    with db.connect(path) as connection:
        for developer_id, name in developers:
            connection.execute(
                "INSERT INTO developers(developer_id,name) VALUES(?,?)",
                (developer_id, name),
            )
            email = f"{developer_id}@assignment-test.invalid"
            cursor = connection.execute(
                "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,1,0,'test')",
                (name, email, password_hash),
            )
            connection.execute(
                "INSERT INTO account_developer_mappings(user_id,developer_id,created_at,updated_at) VALUES(?,?,?,?)",
                (cursor.lastrowid, developer_id, "test", "test"),
            )
            clients[developer_id] = (email, ASGITestClient(main.app, authenticated=False))
        connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,1,0,'test')",
            ("Unmapped test account", "unmapped@assignment-test.invalid", password_hash),
        )
    for email, client in [*clients.values(), ("unmapped@assignment-test.invalid", ASGITestClient(main.app, authenticated=False))]:
        response = client.post("/login", json={"email": email, "password": password})
        assert response.status_code == 200, response.text
    return clients


def _insert_assignment_recommendation(path, developer_id, rank):
    with db.connect(path) as connection:
        cursor = connection.execute(
            """INSERT INTO recommendations
            (created_at,bug_id,product,component,title,description,rank,developer_id,
             final_score,confidence,status,explanation_json)
            VALUES ('2025-01-01T00:00:00Z',101,'p','ui','Issue title','Issue description',
                    ?,?,0.7,0.2,'recommended','{}')""",
            (rank, developer_id),
        )
        return int(cursor.lastrowid)


def test_detail_endpoints_infer_legacy_workflows_without_using_bug_product(tmp_path, monkeypatch):
    target = tmp_path / "legacy-workflow-sources.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    db.init_db(target)
    general_explanation = {
        "components": {"expertise": 0.4},
        "feature_evidence": {"tfidf_sim": 0.2, "component_resolved_count": 3},
    }
    jdt_evidence = {
        "verified_component_assignment_count": 2,
        "days_since_last_component": None,
    }
    jdt_explanation = {
        "ml_score": -1.25,
        "ml_score_type": "uncalibrated Phase 4 LinearSVC decision margin",
        "evidence": jdt_evidence,
        "member2_evidence": jdt_evidence,
    }
    unknown_explanation = {"saved_note": "No stable workflow signature"}
    with db.connect(target) as connection:
        for bug_id in (101, 102, 103):
            connection.execute(
                "INSERT INTO bugs (bug_id,product,component,title,description,created_at,status) "
                "VALUES (?, 'JDT','Core','Legacy report','Description','2025-01-01T00:00:00Z','NEW')",
                (bug_id,),
            )
        for bug_id, developer_id, explanation in (
            (101, "general-synthetic@example.test", general_explanation),
            (102, "verified-jdt@example.test", jdt_explanation),
            (103, "unknown-legacy@example.test", unknown_explanation),
        ):
            connection.execute(
                """INSERT INTO recommendations
                (created_at,bug_id,product,component,title,description,rank,developer_id,
                 final_score,confidence,status,explanation_json)
                VALUES ('2025-01-01T00:00:00Z',?,'JDT','Core','Legacy report','Description',
                        1,?,0.5,0.2,'manual_review',?)""",
                (bug_id, developer_id, jsonlib.dumps(explanation)),
            )

    with ASGITestClient(main.app) as client:
        for bug_id, expected_source in (
            (101, "general_recommender"),
            (102, "member2_jdt_phase4"),
            (103, "unknown_legacy"),
        ):
            result = client.get(f"/api/recommendations/{bug_id}")
            detail = client.get(f"/api/bugs/{bug_id}")
            assert result.status_code == detail.status_code == 200
            assert result.json()["recommendation_source"] == expected_source
            assert detail.json()["recommendation_source"] == expected_source

        general_saved = client.get("/api/recommendations/101").json()["recommendations"][0]
        assert general_saved["feature_evidence"] == general_explanation["feature_evidence"]
        assert "ml_score" not in general_saved
        jdt_saved = client.get("/api/recommendations/102").json()["recommendations"][0]
        assert jdt_saved["ml_score"] == -1.25
        assert jdt_saved["member2_evidence"] == jdt_evidence
        unknown_saved = client.get("/api/recommendations/103").json()["recommendations"][0]
        assert unknown_saved["saved_note"] == unknown_explanation["saved_note"]


def _add_resolved_history(path, developer_id="dev-a"):
    with db.connect(path) as connection:
        connection.executemany(
            """INSERT INTO bugs (bug_id,product,component,title,description,created_at,
               resolved_at,status,assignee) VALUES (?, 'p','other','t','d',?,?,?,?)""",
            [
                (201, "2024-12-01T00:00:00Z", "2024-12-03T00:00:00Z", "RESOLVED", developer_id),
                (202, "2025-02-01T00:00:00Z", "2025-02-03T00:00:00Z", "CLOSED", developer_id),
            ],
        )


def test_existing_recommendation_derives_missing_activity_from_pre_submission_history(tmp_path, monkeypatch):
    target = tmp_path / "legacy-activity.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    _seed_recommendation_database(target)
    _add_resolved_history(target)
    monkeypatch.setattr(main, "find_similar", lambda *_args, **_kwargs: [])

    with ASGITestClient(main.app) as client:
        response = client.get("/api/bugs/101")

    activity = response.json()["recommendations"][0]["synthetic_historical_activity"]
    assert response.status_code == 200
    assert activity == {"last_activity_at": "2024-12-03T00:00:00Z", "days_since_activity": 29.0}
    history = response.json()["recommendations"][0]["recent_activity_history"]
    assert history["recent_resolved_bugs"][0]["bug_id"] == 201
    assert history["recent_resolved_bugs"][0]["component"] == "other"
    assert history["resolved_last_30_days"] == 1


def test_existing_recommendation_preserves_stored_activity_value(tmp_path, monkeypatch):
    target = tmp_path / "stored-activity.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    _seed_recommendation_database(target)
    stored_activity = {"last_activity_at": "2024-11-15T12:00:00Z", "days_since_activity": 46.5}
    with db.connect(target) as connection:
        connection.execute(
            "UPDATE recommendations SET explanation_json=? WHERE bug_id=101",
            (jsonlib.dumps({"synthetic_historical_activity": stored_activity}),),
        )
    _add_resolved_history(target)
    monkeypatch.setattr(main, "find_similar", lambda *_args, **_kwargs: [])

    with ASGITestClient(main.app) as client:
        response = client.get("/api/bugs/101")

    assert response.json()["recommendations"][0]["synthetic_historical_activity"] == stored_activity


def test_existing_recommendation_returns_unavailable_when_no_qualifying_history(tmp_path, monkeypatch):
    target = tmp_path / "missing-activity.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    _seed_recommendation_database(target)
    monkeypatch.setattr(main, "find_similar", lambda *_args, **_kwargs: [])

    with ASGITestClient(main.app) as client:
        response = client.get("/api/bugs/101")

    assert response.json()["recommendations"][0]["synthetic_historical_activity"] == {
        "last_activity_at": None, "days_since_activity": None
    }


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
    assignment_state = results.json()["assignment_state"]
    assert assignment_state["closed"] is False
    with db.connect(target) as connection:
        feedback = connection.execute(
            "SELECT recommendation_id,developer_id,action,created_at FROM feedback ORDER BY feedback_id"
        ).fetchall()
        assert connection.execute("SELECT COUNT(*) FROM bug_assignments WHERE bug_id=101").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM assignment_history WHERE bug_id=101").fetchone()[0] == 0
        bug = connection.execute("SELECT status,assignee FROM bugs WHERE bug_id=101").fetchone()
        assert bug["status"] == "NEW" and bug["assignee"] is None
    assert [row["action"] for row in feedback] == ["accepted", "rejected"]
    assert all(row["recommendation_id"] == recommendation_id for row in feedback)


def test_first_single_assignment_closes_bug_and_blocks_a_second_developer(tmp_path, monkeypatch):
    target = tmp_path / "assignment-permission.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    first_rec_id = _seed_recommendation_database(target)
    with db.connect(target) as connection:
        connection.executemany(
            "INSERT INTO developers(developer_id,name) VALUES(?,?)",
            [("dev-a", "Developer A"), ("dev-b", "Developer B"), ("dev-c", "Developer C")],
        )
        connection.execute("INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,?,?,?)", ("Test Admin", main.LOGIN_ACCOUNT_EMAIL.strip().casefold(), main._hash_password("TestOnly!Password42"), 1, 1, "2025-01-01T00:00:00Z"))
        admin_id = connection.execute("SELECT user_id FROM auth_users WHERE email=?", (main.LOGIN_ACCOUNT_EMAIL.strip().casefold(),)).fetchone()[0]
        connection.execute("INSERT INTO account_developer_mappings(user_id,developer_id,created_at,updated_at) VALUES(?,?,?,?)", (admin_id,"dev-a","2025-01-01T00:00:00Z","2025-01-01T00:00:00Z"))
        second = connection.execute(
            """INSERT INTO recommendations (created_at,bug_id,product,component,title,description,
               rank,developer_id,final_score,confidence,status,explanation_json)
               VALUES ('2025-01-01T00:00:00Z',101,'p','ui','Issue title','Issue description',
               2,'dev-b',0.7,0.2,'recommended','{}')"""
        )
        second_rec_id = int(second.lastrowid)
        third = connection.execute(
            """INSERT INTO recommendations (created_at,bug_id,product,component,title,description,
               rank,developer_id,final_score,confidence,status,explanation_json)
               VALUES ('2025-01-01T00:00:00Z',101,'p','ui','Issue title','Issue description',
               3,'dev-c',0.6,0.1,'recommended','{}')"""
        )
        third_rec_id = int(third.lastrowid)

    with ASGITestClient(main.app) as client:
        unauthenticated = ASGITestClient(main.app, authenticated=False)
        unauthenticated_accept = unauthenticated.post("/api/assignments/accept", json={
            "bug_id": 101, "developer_ids": ["dev-a"], "recommendation_ids": [first_rec_id],
        })
        bypass = client.post("/api/assignments/accept", json={
            "bug_id": 101, "developer_ids": ["dev-a", "dev-b"],
            "recommendation_ids": [first_rec_id, second_rec_id], "approve_multiple": True,
        })
        first = client.post("/api/assignments/accept", json={
            "bug_id": 101, "developer_ids": ["dev-a"], "recommendation_ids": [first_rec_id],
        })
        duplicate_first = client.post("/api/assignments/accept", json={
            "bug_id": 101, "developer_ids": ["dev-a"], "recommendation_ids": [first_rec_id],
        })
        second = client.post("/api/assignments/accept", json={
            "bug_id": 101, "developer_ids": ["dev-b"], "recommendation_ids": [second_rec_id],
        })
        third = client.post("/api/assignments/accept", json={
            "bug_id": 101, "developer_ids": ["dev-c"], "recommendation_ids": [third_rec_id],
        })
        closed_state = client.get("/recommendations/101").json()["assignment_state"]

    assert first.status_code == 200
    assert duplicate_first.status_code == 200
    assert duplicate_first.json()["assigned"] is True
    assert duplicate_first.json()["bug_status"] == "CLOSED"
    assert duplicate_first.json()["assignee"] == "dev-a"
    assert duplicate_first.json()["assignee_name"] == "Developer A"
    assert duplicate_first.json()["idempotent"] is True
    assert unauthenticated_accept.status_code == 401
    assert bypass.status_code == 422
    assert "exactly one developer" in bypass.json()["detail"]
    assert first.json()["assigned"] is True
    assert first.json()["permission_state"] == "single_assignment"
    assert second.status_code == 409
    assert "already closed" in second.json()["detail"]
    assert third.status_code == 409
    assert "already closed" in third.json()["detail"]
    assert closed_state["closed"] is True
    assert closed_state["bug_status"] == "CLOSED"
    assert closed_state["assignee"] == "dev-a"
    assert closed_state["assignee_name"] == "Developer A"
    assert closed_state["assigned_developer_ids"] == ["dev-a"]
    assert closed_state["permission_state"] == "single_assignment"
    with db.connect(target) as connection:
        bug_state = connection.execute("SELECT assignee,status FROM bugs WHERE bug_id=101").fetchone()
        assert bug_state["assignee"] == "dev-a"
        assert bug_state["status"] == "CLOSED"
        task = connection.execute("SELECT developer_id,status,assigned_at,deadline_at FROM active_tasks WHERE bug_id=101").fetchone()
        assert task["developer_id"] == "dev-a" and task["status"] == "assigned"
        assert task["assigned_at"].endswith("Z") and task["deadline_at"].endswith("Z")
        assert connection.execute("SELECT COUNT(*) FROM assignment_history WHERE bug_id=101 AND event='accepted'").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM bug_assignments WHERE bug_id=101 AND state='assigned'").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM active_tasks WHERE bug_id=101").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM assignment_permissions WHERE bug_id=101").fetchone()[0] == 0
        assert [row["action"] for row in connection.execute(
            "SELECT action FROM feedback ORDER BY feedback_id").fetchall()] == ["accepted"]


def test_mapped_acceptance_is_global_persisted_and_blocks_all_other_developers(tmp_path, monkeypatch):
    target = tmp_path / "global-exclusive-assignment.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    first_rec_id = _seed_recommendation_database(target)
    clients = _mapped_assignment_clients(
        target, [("dev-a", "Developer A"), ("dev-b", "Developer B"), ("dev-c", "Developer C")]
    )
    second_rec_id = _insert_assignment_recommendation(target, "dev-b", 2)
    third_rec_id = _insert_assignment_recommendation(target, "dev-c", 3)
    client_a = clients["dev-a"][1]
    client_b = clients["dev-b"][1]
    client_c = clients["dev-c"][1]
    unmapped = ASGITestClient(main.app, authenticated=False)
    assert unmapped.post("/login", json={
        "email": "unmapped@assignment-test.invalid", "password": "TestOnly!Password42",
    }).status_code == 200

    initial = client_a.get("/api/recommendations/101").json()["assignment_state"]
    assert initial["closed"] is False and initial["assigned_developer_ids"] == []
    # Both unauthorized mapping attempts leave the bug open.
    spoofed = client_b.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["dev-a"], "recommendation_ids": [first_rec_id],
    })
    unmapped_attempt = unmapped.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["dev-a"], "recommendation_ids": [first_rec_id],
    })
    assert spoofed.status_code == unmapped_attempt.status_code == 403

    accepted = client_a.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["dev-a"], "recommendation_ids": [first_rec_id],
    })
    duplicate = client_a.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["dev-a"], "recommendation_ids": [first_rec_id],
    })
    blocked_b = client_b.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["dev-b"], "recommendation_ids": [second_rec_id],
    })
    blocked_c = client_c.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["dev-c"], "recommendation_ids": [third_rec_id],
    })
    reloaded = client_b.get("/api/recommendations/101")

    assert accepted.status_code == 200 and accepted.json()["assignee_name"] == "Developer A"
    assert duplicate.status_code == 200 and duplicate.json()["idempotent"] is True
    assert blocked_b.status_code == blocked_c.status_code == 409
    assert "Developer A" in blocked_b.json()["detail"] and "Developer A" in blocked_c.json()["detail"]
    assert reloaded.status_code == 200
    state = reloaded.json()["assignment_state"]
    assert state["closed"] is True
    assert state["bug_status"] == "CLOSED"
    assert state["assignee"] == "dev-a" and state["assignee_name"] == "Developer A"
    assert state["assigned_developer_ids"] == ["dev-a"]
    with db.connect(target) as connection:
        bug = connection.execute("SELECT status,assignee FROM bugs WHERE bug_id=101").fetchone()
        assert bug["status"] == "CLOSED" and bug["assignee"] == "dev-a"
        assert connection.execute("SELECT COUNT(*) FROM active_tasks WHERE bug_id=101").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM bug_assignments WHERE bug_id=101 AND state='assigned'").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM assignment_history WHERE bug_id=101 AND event='accepted'").fetchone()[0] == 1
        assert connection.execute(
            "SELECT COUNT(*) FROM feedback f JOIN recommendations r ON r.rec_id=f.recommendation_id "
            "WHERE r.bug_id=101 AND f.action='accepted'"
        ).fetchone()[0] == 1


def test_simultaneous_different_developer_accepts_have_exactly_one_winner(tmp_path, monkeypatch):
    target = tmp_path / "concurrent-exclusive-assignment.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    first_rec_id = _seed_recommendation_database(target)
    clients = _mapped_assignment_clients(target, [("dev-a", "Developer A"), ("dev-b", "Developer B")])
    second_rec_id = _insert_assignment_recommendation(target, "dev-b", 2)
    request_a = {"bug_id": 101, "developer_ids": ["dev-a"], "recommendation_ids": [first_rec_id]}
    request_b = {"bug_id": 101, "developer_ids": ["dev-b"], "recommendation_ids": [second_rec_id]}

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_a = executor.submit(clients["dev-a"][1].post, "/api/assignments/accept", json=request_a)
        future_b = executor.submit(clients["dev-b"][1].post, "/api/assignments/accept", json=request_b)
        response_a, response_b = future_a.result(timeout=15), future_b.result(timeout=15)

    assert sorted([response_a.status_code, response_b.status_code]) == [200, 409]
    winner = response_a.json() if response_a.status_code == 200 else response_b.json()
    assert winner["assigned"] is True
    with db.connect(target) as connection:
        bug = connection.execute("SELECT status,assignee FROM bugs WHERE bug_id=101").fetchone()
        assert bug["status"] == "CLOSED" and bug["assignee"] == winner["assignee"]
        assert connection.execute("SELECT COUNT(*) FROM active_tasks WHERE bug_id=101").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM bug_assignments WHERE bug_id=101 AND state='assigned'").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM assignment_history WHERE bug_id=101 AND event='accepted'").fetchone()[0] == 1


def test_admin_developer_mapping_management_authorization_and_constraints(tmp_path, monkeypatch):
    target = tmp_path / "developer-mappings.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    db.init_db(target)
    password = main._hash_password("TestOnly!Password42")
    with db.connect(target) as connection:
        connection.executemany("INSERT INTO developers(developer_id,name) VALUES(?,?)", [("dev-a","A"),("dev-b","B")])
        connection.executemany("INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,1,?,?)", [("Admin",main.LOGIN_ACCOUNT_EMAIL.strip().casefold(),password,1,"t"),("Member","member-mapping@test.invalid",password,0,"t")])
        admin_id=connection.execute("SELECT user_id FROM auth_users WHERE email=?",(main.LOGIN_ACCOUNT_EMAIL.strip().casefold(),)).fetchone()[0]
        member_id=connection.execute("SELECT user_id FROM auth_users WHERE email='member-mapping@test.invalid'").fetchone()[0]
    def login(email):
        client=ASGITestClient(main.app,authenticated=False)
        response=client.post("/login",json={"email":email,"password":"TestOnly!Password42"})
        assert response.status_code==200
        return client
    admin=login(main.LOGIN_ACCOUNT_EMAIL)
    member=login("member-mapping@test.invalid")
    admin_identity=admin.get("/api/auth/me")
    member_identity=member.get("/api/auth/me")
    created=admin.post("/api/admin/developer-mappings",json={"user_id":member_id,"developer_id":"dev-a"})
    listed=admin.get("/api/admin/developer-mappings")
    duplicate=admin.post("/api/admin/developer-mappings",json={"user_id":admin_id,"developer_id":"dev-a"})
    unknown_account=admin.post("/api/admin/developer-mappings",json={"user_id":99999,"developer_id":"dev-b"})
    unknown_developer=admin.post("/api/admin/developer-mappings",json={"user_id":admin_id,"developer_id":"missing"})
    changed=admin.post("/api/admin/developer-mappings",json={"user_id":member_id,"developer_id":"dev-b"})
    forbidden_list=member.get("/api/admin/developer-mappings")
    forbidden_modify=member.post("/api/admin/developer-mappings",json={"user_id":member_id,"developer_id":"dev-a"})
    assert created.status_code==200 and listed.status_code==200
    assert any(row["developer_id"]=="dev-a" for row in listed.json()["items"])
    assert admin_identity.status_code == member_identity.status_code == 200
    assert admin_identity.json()["is_admin"] is True
    assert member_identity.json()["is_admin"] is False
    assert member_identity.json()["developer_id"] is None
    assert {"accounts", "developers"} <= listed.json().keys()
    listed_account = next(row for row in listed.json()["accounts"] if row["user_id"] == member_id)
    assert listed_account["email"] == "member-mapping@test.invalid"
    assert "password_hash" not in listed_account and "password" not in listed_account
    assert duplicate.status_code==409
    assert unknown_account.status_code==404 and unknown_developer.status_code==404
    assert changed.status_code==200 and changed.json()["developer_id"]=="dev-b"
    assert forbidden_list.status_code==forbidden_modify.status_code==403
    with db.connect(target) as connection:
        mapping=connection.execute("SELECT developer_id FROM account_developer_mappings WHERE user_id=?",(member_id,)).fetchone()
        assert mapping["developer_id"]=="dev-b"
        connection.execute("INSERT INTO bugs(bug_id,status) VALUES(900,'NEW')")
        connection.execute("INSERT INTO active_tasks(bug_id,developer_id,assigned_at,deadline_at,status,updated_at) VALUES(900,'dev-b','t','t','assigned','t')")
    blocked=admin.post("/api/admin/developer-mappings",json={"user_id":member_id,"developer_id":"dev-a"})
    assert blocked.status_code==409


@pytest.mark.parametrize("product", ["General", "JDT"])
def test_unmapped_admin_can_accept_any_recommended_developer_and_history_records_actor(tmp_path, monkeypatch, product):
    target = tmp_path / f"admin-any-candidate-{product.lower()}.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    db.init_db(target)
    if product == "General":
        with db.connect(target) as connection:
            connection.execute("INSERT INTO developers(developer_id,name) VALUES('general-dev','General Developer')")
            connection.execute("INSERT INTO bugs(bug_id,product,title,status) VALUES(401,'General','General issue','NEW')")
            recommendation_id = connection.execute(
                "INSERT INTO recommendations(created_at,bug_id,product,rank,developer_id,final_score,confidence,status,explanation_json) VALUES('t',401,'General',1,'general-dev',0.5,0.2,'recommended','{}')"
            ).lastrowid
    else:
        monkeypatch.setattr(main, "load_default_jdt_registry", lambda: type("Registry", (), {"candidate_developer_ids": ("jdt-candidate@example.test",)})())
        with db.connect(target) as connection:
            connection.execute("INSERT INTO bugs(bug_id,product,title,status) VALUES(402,'JDT','JDT issue','NEW')")
            recommendation_id = connection.execute(
                "INSERT INTO recommendations(created_at,bug_id,product,rank,developer_id,final_score,confidence,status,explanation_json) VALUES('t',402,'JDT',1,'jdt-candidate@example.test',0.5,0.2,'recommended',?)",
                (jsonlib.dumps({"recommendation_source": main.JDT_RECOMMENDATION_SOURCE}),),
            ).lastrowid
    with db.connect(target) as connection:
        connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,?,?,?)",
            ("Unmapped admin", "admin-any@example.test", main._hash_password("Admin-Test-Password!42"), 1, 1, "t"),
        )
        admin_id = connection.execute("SELECT last_insert_rowid()").fetchone()[0]
    client = ASGITestClient(main.app, authenticated=False)
    assert client.post("/login", json={
        "email": "admin-any@example.test", "password": "Admin-Test-Password!42",
    }).status_code == 200
    developer_id = "general-dev" if product == "General" else "jdt-candidate@example.test"
    bug_id = 401 if product == "General" else 402
    request_data = {"bug_id": bug_id, "developer_ids": [developer_id], "recommendation_ids": [recommendation_id]}
    accepted = client.post("/api/assignments/accept", json=request_data)
    retry = client.post("/api/assignments/accept", json=request_data)
    state = client.get(f"/api/recommendations/{bug_id}").json()["assignment_state"]

    assert accepted.status_code == 200
    assert accepted.json()["assignee"] == developer_id
    assert accepted.json()["accepted_by_user_id"] == admin_id
    assert accepted.json()["accepted_by_admin"] is True
    assert retry.status_code == 200 and retry.json()["idempotent"] is True
    assert state["closed"] is True and state["assignee"] == developer_id
    assert state["accepted_by_user_id"] == admin_id and state["accepted_by_admin"] is True
    with db.connect(target) as connection:
        history = connection.execute(
            "SELECT actor_user_id,new_developer_id,actor_is_admin,reason FROM assignment_history WHERE bug_id=? AND event='accepted'",
            (bug_id,),
        ).fetchone()
        assert history["actor_user_id"] == admin_id
        assert history["new_developer_id"] == developer_id
        assert history["actor_is_admin"] == 1
        assert history["reason"] == "accepted_by_administrator"


def test_admin_accept_rejects_developer_outside_bug_shortlist(tmp_path, monkeypatch):
    target = tmp_path / "admin-nonshortlisted.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    recommendation_id = _seed_recommendation_database(target)
    with db.connect(target) as connection:
        connection.execute("INSERT INTO developers(developer_id,name) VALUES('dev-b','Developer B')")
        connection.execute("INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,?,?,?)", ("Admin", "admin-nonshortlisted@example.test", main._hash_password("Admin-Test-Password!42"), 1, 1, "t"))
    client = ASGITestClient(main.app, authenticated=False)
    assert client.post("/login", json={"email": "admin-nonshortlisted@example.test", "password": "Admin-Test-Password!42"}).status_code == 200
    response = client.post("/api/assignments/accept", json={
        "bug_id": 101, "developer_ids": ["dev-b"], "recommendation_ids": [recommendation_id],
    })
    assert response.status_code == 404


def test_unverified_mapped_nonadmin_cannot_accept(tmp_path, monkeypatch):
    target = tmp_path / "unverified-mapped-accept.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    recommendation_id = _seed_recommendation_database(target)
    password = main._hash_password("Member-Test-Password!42")
    with db.connect(target) as connection:
        connection.execute("INSERT INTO developers(developer_id,name) VALUES('dev-a','Developer A')")
        cursor = connection.execute("INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,?,?,?)", ("Pending", "pending-map@example.test", password, 0, 0, "t"))
        connection.execute("INSERT INTO account_developer_mappings(user_id,developer_id,created_at,updated_at) VALUES(?,?,?,?)", (cursor.lastrowid, "dev-a", "t", "t"))
    client = ASGITestClient(main.app, authenticated=False)
    assert client.post("/login", json={"email": "pending-map@example.test", "password": "Member-Test-Password!42"}).status_code == 200
    response = client.post("/api/assignments/accept", json={"bug_id": 101, "developer_ids": ["dev-a"], "recommendation_ids": [recommendation_id]})
    assert response.status_code == 403


def test_assignment_accept_route_registers_post_and_rejects_other_methods(tmp_path, monkeypatch):
    target = tmp_path / "assignment-route-method.db"
    monkeypatch.setattr(db, "DB_PATH", target)
    db.init_db(target)
    password = main._hash_password("TestOnly!Password42")
    with db.connect(target) as connection:
        connection.execute("INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,1,1,'t')", ("Admin",main.LOGIN_ACCOUNT_EMAIL.strip().casefold(),password))
    with ASGITestClient(main.app) as client:
        post_method = client.post("/api/assignments/accept",json={"bug_id":1,"developer_ids":["dev-a"],"recommendation_ids":[1]})
    registered = [route for route in main.app.routes if route.path == "/api/assignments/accept"]
    assert len(registered) == 1 and registered[0].methods == {"POST"}
    assert post_method.status_code != 405
    assert post_method.status_code == 404  # Route matched POST; bug does not exist.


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
