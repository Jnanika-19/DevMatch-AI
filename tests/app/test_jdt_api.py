from __future__ import annotations

import copy
from datetime import datetime, timezone
import sqlite3

import pytest

from src.app import db, main
from src.app.jdt_adapter import recommend_jdt
from src.app.jdt_adapter import JdtBugRequest
from src.scoring.engine import final_rank_jdt as real_final_rank_jdt
from tests.app.test_api import ASGITestClient


VALID_BUG = {
    "product": "jdt",
    "component": "core",
    "title": "Compiler reports an incorrect diagnostic",
    "description": "The diagnostic appears for a valid source file.",
    "severity": "major",
    "priority": "P2",
}


def _prepare_isolated_jdt_api(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "jdt-api.db")
    db.init_db()
    actual_result = recommend_jdt(JdtBugRequest.model_validate(VALID_BUG), top_k=79)
    monkeypatch.setattr(
        main, "recommend_jdt", lambda _request, *, top_k: copy.deepcopy(actual_result)
    )
    return db.DB_PATH, actual_result


def test_jdt_post_scores_full_roster_then_returns_top_k(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "jdt-api-top-k.db")
    db.init_db()
    calls = {"recommend_top_k": None, "scorer_count": None, "scorer_top_k": None}
    real_recommend_jdt = main.recommend_jdt

    def capture_recommend(request, *, top_k):
        calls["recommend_top_k"] = top_k
        return real_recommend_jdt(request, top_k=top_k)

    def capture_scorer(candidates, *, top_k):
        calls["scorer_count"] = len(candidates)
        calls["scorer_top_k"] = top_k
        return real_final_rank_jdt(candidates, top_k=top_k)

    def forbidden_general_pipeline(*_args, **_kwargs):
        pytest.fail("A JDT submission must not enter the General pipeline.")

    monkeypatch.setattr(main, "recommend_jdt", capture_recommend)
    monkeypatch.setattr(main, "final_rank_jdt", capture_scorer)
    monkeypatch.setattr(main, "run_pipeline", forbidden_general_pipeline)

    with ASGITestClient(main.app) as client:
        response = client.post("/api/jdt/bugs?top_k=3", json=VALID_BUG)
        roster_response = client.get("/api/jdt/developers")
        bug_id = response.json().get("bug", {}).get("bug_id")
        bug_detail_response = client.get(f"/api/bugs/{bug_id}") if bug_id else None
        recommendation_response = client.get(f"/api/recommendations/{bug_id}") if bug_id else None

    assert response.status_code == 200, response.text
    payload = response.json()
    assert calls == {"recommend_top_k": 79, "scorer_count": 79, "scorer_top_k": 3}
    assert payload["candidate_count"] == 79
    assert isinstance(bug_id, int)
    assert payload["recommendation_source"] == "member2_jdt_phase4"
    assert payload["similar_bugs"] == []
    assert len(payload["recommendations"]) == 3
    verified_ids = {item["developer_id"] for item in roster_response.json()["items"]}
    assert all(item["developer_id"] in verified_ids for item in payload["recommendations"])
    assert [item["rank"] for item in payload["recommendations"]] == [1, 2, 3]
    assert [item["member2_rank"] for item in payload["recommendations"]] == [1, 2, 3]
    assert [item["final_rank"] for item in payload["recommendations"]] == [1, 2, 3]
    assert payload["bug"]["product"] == "JDT"
    assert payload["bug"]["component"] == "Core"

    stamp = datetime.fromisoformat(payload["prediction_timestamp"].replace("Z", "+00:00"))
    assert stamp.tzinfo is not None and stamp.utcoffset() is not None
    assert stamp <= datetime.now(timezone.utc)
    assert payload["created_at"] == payload["prediction_timestamp"]

    first = payload["recommendations"][0]
    assert first["recommendation_source"] == "member2_jdt_phase4"
    assert first["final_score_type"] == "ordinal rank utility; not probability or model confidence"
    assert first["ml_score_type"] == "uncalibrated Phase 4 LinearSVC decision margin"
    assert first["confidence_type"] == "heuristic evidence support; uncalibrated"
    assert isinstance(first["final_score"], (int, float))
    assert isinstance(first["ml_score"], (int, float))
    assert isinstance(first["confidence"], (int, float))
    assert first["candidate_history_status"] in {
        "cold_start", "no_component_history", "has_component_history"
    }
    assert first["components"]["workload"] is None
    assert first["workload_status"] == "unknown"
    assert "evidence" in first and "model_contribution" in first and "explanations" in first
    assert "model_contribution" in first["evidence"] or first["model_contribution"] is not None
    assert first["recency_score"] == first["components"]["recency"]
    assert "days_since_last_component" in first["member2_evidence"]
    assert bug_detail_response.status_code == 200
    assert recommendation_response.status_code == 200
    assert bug_detail_response.json()["recommendation_source"] == "member2_jdt_phase4"
    assert recommendation_response.json()["recommendation_source"] == "member2_jdt_phase4"
    assert len(bug_detail_response.json()["recommendations"]) == 3
    retrieved = recommendation_response.json()["recommendations"]
    assert [item["developer_id"] for item in retrieved] == [
        item["developer_id"] for item in payload["recommendations"]
    ]
    assert retrieved[0]["model_contribution"] == first["model_contribution"]
    assert retrieved[0]["member2_evidence"] == first["member2_evidence"]
    assert retrieved[0]["recency_score"] == first["recency_score"]
    assert retrieved[0]["confidence_type"] == first["confidence_type"]
    assert retrieved[0]["components"]["workload"] is None


@pytest.mark.parametrize("top_k", [5, 10])
def test_jdt_post_accepts_object_payload_and_returns_requested_shortlist(top_k, tmp_path, monkeypatch):
    _prepare_isolated_jdt_api(tmp_path, monkeypatch)
    with ASGITestClient(main.app) as client:
        response = client.post(f"/api/jdt/bugs?top_k={top_k}", json=VALID_BUG)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["bug"]["product"] == "JDT"
    assert len(payload["recommendations"]) == top_k
    assert [item["rank"] for item in payload["recommendations"]] == list(range(1, top_k + 1))


def test_jdt_post_rejects_non_object_json_body_with_validation_error(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "jdt-non-object.db")
    db.init_db()
    with ASGITestClient(main.app) as client:
        response = client.request(
            "POST", "/api/jdt/bugs?top_k=5", b"null",
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422
    assert any(error["type"] == "model_attributes_type" for error in response.json()["detail"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("product", "Platform"),
        ("component", "compiler"),
        ("severity", "urgent"),
        ("priority", "P0"),
    ],
)
def test_jdt_post_rejects_unverified_request_values(field, value):
    body = dict(VALID_BUG)
    body[field] = value
    with ASGITestClient(main.app) as client:
        response = client.post("/api/jdt/bugs", json=body)
    assert response.status_code == 422


def test_jdt_post_rejects_user_supplied_historical_timestamp():
    body = {**VALID_BUG, "prediction_timestamp": "2020-01-01T00:00:00Z"}
    with ASGITestClient(main.app) as client:
        response = client.post("/api/jdt/bugs", json=body)
    assert response.status_code == 422


def test_jdt_developer_routes_use_verified_roster_only(monkeypatch):
    def forbid_database_access(*args, **kwargs):
        raise AssertionError("JDT roster routes must not access the legacy SQLite database.")

    with ASGITestClient(main.app) as client:
        monkeypatch.setattr(db, "connect", forbid_database_access)
        roster_response = client.get("/api/jdt/developers")
        assert roster_response.status_code == 200, roster_response.text
        roster = roster_response.json()
        assert roster["source"] == "verified_jdt_training_history"
        assert roster["count"] == 79
        assert len(roster["items"]) == 79
        assert all("developer_id" in item and "verified_assignment_count" in item for item in roster["items"])
        assert all("name" not in item and "email" not in item for item in roster["items"])

        developer_id = roster["items"][0]["developer_id"]
        profile_response = client.get(f"/api/jdt/developers/{developer_id}")
        assert profile_response.status_code == 200
        assert profile_response.json()["developer"]["developer_id"] == developer_id
        assert client.get("/api/jdt/developers/not-a-verified-jdt-id").status_code == 404


def test_jdt_persistence_round_trip_and_legacy_roster_separation(tmp_path, monkeypatch):
    database_path, actual_result = _prepare_isolated_jdt_api(tmp_path, monkeypatch)
    with db.connect() as connection:
        # This row stands for the existing legacy directory contract. It is
        # deliberately not mapped to any JDT candidate.
        connection.execute(
            "INSERT INTO developers VALUES(?,?,?)",
            ("legacy-developer-fixture", "Legacy Fixture", None),
        )

    with ASGITestClient(main.app) as client:
        submitted = client.post("/api/jdt/bugs?top_k=3", json=VALID_BUG)
        assert submitted.status_code == 200, submitted.text
        bug_id = submitted.json()["bug"]["bug_id"]

        recommendations_response = client.get(f"/api/recommendations/{bug_id}")
        bug_detail_response = client.get(f"/api/bugs/{bug_id}")

    assert recommendations_response.status_code == 200
    persisted = recommendations_response.json()["recommendations"]
    assert len(persisted) == 3
    assert all(isinstance(item.get("rec_id"), int) and item["rec_id"] > 0 for item in persisted)
    assert recommendations_response.json()["assignment_state"]["closed"] is False
    expected = real_final_rank_jdt(actual_result["recommendations"], top_k=3)
    assert bug_detail_response.status_code == 200
    assert len(bug_detail_response.json()["recommendations"]) == 3

    for item, original in zip(persisted, expected, strict=True):
        assert item["recommendation_source"] == "member2_jdt_phase4"
        assert item["prediction_timestamp"] == actual_result["prediction_timestamp"]
        assert item["member2_rank"] == item["rank"]
        assert item["rank_utility"] == item["final_score"]
        assert item["rank_utility_type"] == "ordinal rank utility; not probability or model confidence"
        assert item["ml_score_type"] == "uncalibrated Phase 4 LinearSVC decision margin"
        assert "ml_score" in item
        assert "confidence" in item
        assert item["confidence_type"] == "heuristic evidence support; uncalibrated"
        assert "evidence" in item and "model_contribution" in item and "explanations" in item
        assert "candidate_history_status" in item
        assert item["components"]["workload"] is None
        assert item["workload_status"] == "unknown"
        assert item["similar_bugs"] == []
        for field in (
            "developer_id", "rank", "final_score", "final_score_type", "ml_score",
            "ml_score_type", "confidence", "confidence_type", "evidence",
            "model_contribution", "explanations", "candidate_history_status",
            "components", "member2_evidence", "feature_evidence", "recency_score",
        ):
            assert item[field] == original[field]

    with db.connect(database_path) as connection:
        bug_count = connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0]
        recommendation_count = connection.execute(
            "SELECT COUNT(*) FROM recommendations WHERE bug_id = ?", (bug_id,)
        ).fetchone()[0]
        legacy_ids = {
            row[0] for row in connection.execute("SELECT developer_id FROM developers")
        }
        jdt_ids = {
            row[0] for row in connection.execute(
                "SELECT developer_id FROM recommendations WHERE bug_id = ?", (bug_id,)
            )
        }
    assert bug_count == 1
    assert recommendation_count == 3
    assert legacy_ids == {"legacy-developer-fixture"}
    assert jdt_ids.isdisjoint(legacy_ids)


def test_saved_jdt_recommendation_can_be_accepted_by_its_persisted_id(tmp_path, monkeypatch):
    database_path, actual_result = _prepare_isolated_jdt_api(tmp_path, monkeypatch)
    developer_id = actual_result["recommendations"][0]["developer_id"]
    with db.connect(database_path) as connection:
        connection.execute(
            "INSERT OR IGNORE INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,?,?,?)",
            ("Isolated test admin", main.LOGIN_ACCOUNT_EMAIL.strip().casefold(),
             main._hash_password("TestOnly!Password42"), 1, 1, "2025-01-01T00:00:00Z"),
        )

    with ASGITestClient(main.app) as client:
        submitted = client.post("/api/jdt/bugs?top_k=5", json=VALID_BUG)
        assert submitted.status_code == 200, submitted.text
        bug_id = submitted.json()["bug"]["bug_id"]
        saved = client.get(f"/api/recommendations/{bug_id}")
        assert saved.status_code == 200, saved.text
        recommendation = next(
            item for item in saved.json()["recommendations"]
            if item["developer_id"] == developer_id
        )

        # The explicit fixture row models an admin-managed legacy directory
        # entry required by the existing assignment foreign keys.
        with db.connect(database_path) as connection:
            connection.execute(
                "INSERT INTO developers(developer_id,name) VALUES(?,?)",
                (developer_id, "JDT test developer"),
            )
        accepted = client.post("/api/assignments/accept", json={
            "bug_id": bug_id,
            "developer_ids": [developer_id],
            "recommendation_ids": [recommendation["rec_id"]],
        })

    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["assigned"] is True
    assert accepted.json()["assignee"] == developer_id
    assert accepted.json()["assignee_name"] == "JDT test developer"
    with db.connect(database_path) as connection:
        bug = connection.execute(
            "SELECT status,assignee FROM bugs WHERE bug_id=?", (bug_id,)
        ).fetchone()
        task = connection.execute(
            "SELECT developer_id,status FROM active_tasks WHERE bug_id=?", (bug_id,)
        ).fetchone()
        history = connection.execute(
            "SELECT event,new_developer_id FROM assignment_history WHERE bug_id=?", (bug_id,)
        ).fetchall()
    assert bug["status"] == "CLOSED" and bug["assignee"] == developer_id
    assert task["developer_id"] == developer_id and task["status"] == "assigned"
    assert [(row["event"], row["new_developer_id"]) for row in history] == [("accepted", developer_id)]
    with ASGITestClient(main.app) as client:
        reloaded = client.get(f"/api/recommendations/{bug_id}")
    assert reloaded.status_code == 200
    assert reloaded.json()["bug"]["status"] == "CLOSED"
    assert reloaded.json()["assignment_state"]["assignee_name"] == "JDT test developer"
    assert reloaded.json()["assignment_state"]["assigned_developer_ids"] == [developer_id]


def test_mapped_jdt_developers_can_accept_only_once_without_general_directory_rows(tmp_path, monkeypatch):
    database_path, actual_result = _prepare_isolated_jdt_api(tmp_path, monkeypatch)
    developer_a, developer_b = [item["developer_id"] for item in actual_result["recommendations"][:2]]
    password = "TestOnly!Password42"
    with db.connect(database_path) as connection:
        connection.execute(
            "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,1,1,'test')",
            ("Isolated admin", main.LOGIN_ACCOUNT_EMAIL.strip().casefold(), main._hash_password(password)),
        )
        admin_id = connection.execute(
            "SELECT user_id FROM auth_users WHERE email=?", (main.LOGIN_ACCOUNT_EMAIL.strip().casefold(),)
        ).fetchone()[0]
        accounts = {}
        for developer_id, name, email in (
            (developer_a, "Mapped JDT One", "jdt-one@example.test"),
            (developer_b, "Mapped JDT Two", "jdt-two@example.test"),
        ):
            cursor = connection.execute(
                "INSERT INTO auth_users(name,email,password_hash,is_verified,is_admin,created_at) VALUES(?,?,?,1,0,'test')",
                (name, email, main._hash_password(password)),
            )
            accounts[developer_id] = (int(cursor.lastrowid), name, email)

    with ASGITestClient(main.app) as admin:
        for developer_id, (user_id, _name, _email) in accounts.items():
            mapped = admin.post(
                "/api/admin/developer-mappings",
                json={"user_id": user_id, "developer_id": developer_id},
            )
            assert mapped.status_code == 200, mapped.text
        submitted = admin.post("/api/jdt/bugs?top_k=5", json=VALID_BUG)
        assert submitted.status_code == 200, submitted.text
        bug_id = submitted.json()["bug"]["bug_id"]
        saved = admin.get(f"/api/recommendations/{bug_id}").json()
        rec_by_developer = {item["developer_id"]: item["rec_id"] for item in saved["recommendations"]}

    clients = {}
    for developer_id, (_user_id, _name, email) in accounts.items():
        client = ASGITestClient(main.app, authenticated=False)
        login = client.post("/login", json={"email": email, "password": password})
        assert login.status_code == 200, login.text
        clients[developer_id] = client

    accepted = clients[developer_a].post("/api/assignments/accept", json={
        "bug_id": bug_id,
        "developer_ids": [developer_a],
        "recommendation_ids": [rec_by_developer[developer_a]],
    })
    retry = clients[developer_a].post("/api/assignments/accept", json={
        "bug_id": bug_id,
        "developer_ids": [developer_a],
        "recommendation_ids": [rec_by_developer[developer_a]],
    })
    conflict = clients[developer_b].post("/api/assignments/accept", json={
        "bug_id": bug_id,
        "developer_ids": [developer_b],
        "recommendation_ids": [rec_by_developer[developer_b]],
    })
    reloaded = clients[developer_b].get(f"/api/recommendations/{bug_id}")

    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["assignee_name"] == accounts[developer_a][1]
    assert retry.status_code == 200 and retry.json()["idempotent"] is True
    assert conflict.status_code == 409
    assert reloaded.status_code == 200
    assert reloaded.json()["bug"]["status"] == "CLOSED"
    assert reloaded.json()["assignment_state"]["assignee_name"] == accounts[developer_a][1]
    assert reloaded.json()["assignment_state"]["assigned_developer_ids"] == [developer_a]
    with db.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM developers WHERE developer_id IN (?,?)", (developer_a, developer_b)).fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM active_tasks WHERE bug_id=?", (bug_id,)).fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM bug_assignments WHERE bug_id=? AND state='assigned'", (bug_id,)).fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM assignment_history WHERE bug_id=? AND event='accepted'", (bug_id,)).fetchone()[0] == 1


def test_jdt_idempotency_key_prevents_retry_duplicate_and_rejects_mismatch(tmp_path, monkeypatch):
    database_path, _ = _prepare_isolated_jdt_api(tmp_path, monkeypatch)
    headers = {"Idempotency-Key": "jdt-request-2026-001"}
    with ASGITestClient(main.app) as client:
        first = client.post("/api/jdt/bugs?top_k=2", json=VALID_BUG, headers=headers)
        retry = client.post("/api/jdt/bugs?top_k=2", json=VALID_BUG, headers=headers)
        changed = {**VALID_BUG, "title": "A different JDT report"}
        conflict = client.post("/api/jdt/bugs?top_k=2", json=changed, headers=headers)

    assert first.status_code == retry.status_code == 200
    assert first.json()["bug"]["bug_id"] == retry.json()["bug"]["bug_id"]
    assert conflict.status_code == 409
    with db.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bugs").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0] == 2


def test_jdt_database_failure_does_not_return_success(tmp_path, monkeypatch):
    _prepare_isolated_jdt_api(tmp_path, monkeypatch)

    def fail_database(*args, **kwargs):
        raise sqlite3.OperationalError("isolated test database failure")

    with ASGITestClient(main.app) as client:
        monkeypatch.setattr(db, "connect", fail_database)
        response = client.post("/api/jdt/bugs", json=VALID_BUG)

    assert response.status_code == 503
    assert response.json()["detail"] == "JDT submission could not be persisted."


def test_related_bug_service_does_not_change_linear_svc_recommendations(
    tmp_path, monkeypatch
):
    _, model_result = _prepare_isolated_jdt_api(tmp_path, monkeypatch)
    expected = real_final_rank_jdt(model_result["recommendations"], top_k=3)

    def forbid_related_retrieval(*_args, **_kwargs):
        pytest.fail("The recommendation route must remain independent of SBERT retrieval.")

    monkeypatch.setattr(main, "find_jdt_related_bugs", forbid_related_retrieval)
    with ASGITestClient(main.app) as client:
        response = client.post("/api/jdt/bugs?top_k=3", json=VALID_BUG)

    assert response.status_code == 200, response.text
    actual = response.json()["recommendations"]
    assert [
        (item["developer_id"], item["ml_score"], item["final_score"], item["rank"])
        for item in actual
    ] == [
        (item["developer_id"], item["ml_score"], item["final_score"], item["rank"])
        for item in expected
    ]
