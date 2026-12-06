import json
from types import SimpleNamespace

from src.app import db, main
from tests.app.test_api import ASGITestClient


def test_overview_returns_aggregates_and_recent_reports_read_only(tmp_path, monkeypatch):
    database_path = tmp_path / "overview.db"
    monkeypatch.setattr(db, "DB_PATH", database_path)
    monkeypatch.setattr(
        main,
        "_jdt_registry_or_503",
        lambda: SimpleNamespace(candidate_developer_ids=("jdt-a", "jdt-b")),
    )
    db.init_db()
    with db.connect() as connection:
        connection.executemany(
            """INSERT INTO bugs (bug_id,title,component,created_at,status)
               VALUES (?,?,?,?,?)""",
            [
                (1, "Resolved report", "core", "2025-01-01T00:00:00Z", "RESOLVED"),
                (2, "Open report", "ui", "2025-01-02T00:00:00Z", "NEW"),
            ],
        )
        connection.execute("INSERT INTO developers (developer_id,name) VALUES (?,?)", ("dev-a", "Alex"))
        connection.executemany(
            """INSERT INTO recommendations
               (created_at,bug_id,rank,developer_id,final_score,confidence,status,explanation_json)
               VALUES (?,?,?,?,?,?,?,?)""",
            [
                ("2025-01-01T00:00:00Z", 1, 1, "dev-a", 0.8, 0.7, "recommended", "{}"),
                ("2025-01-02T00:00:00Z", 2, 1, "dev-a", 0.4, 0.3, "manual_review", "{}"),
            ],
        )

    with ASGITestClient(main.app) as client:
        response = client.get("/api/overview")

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "total_bugs",
        "resolved_bugs",
        "unresolved_bugs",
        "recommendation_count",
        "developer_count",
        "status_breakdown",
        "recent_reports",
    }
    assert all(type(payload[key]) is int for key in (
        "total_bugs",
        "resolved_bugs",
        "unresolved_bugs",
        "recommendation_count",
        "developer_count",
    ))
    assert payload["total_bugs"] == 2
    assert payload["resolved_bugs"] == 1
    assert payload["unresolved_bugs"] == 1
    assert payload["recommendation_count"] == 2
    assert payload["developer_count"] == 3
    assert payload["status_breakdown"] == {"manual_review": 1, "recommended": 1}
    assert [report["bug_id"] for report in payload["recent_reports"]] == [2, 1]


def test_overview_template_has_no_legacy_developer_wording():
    app_source = (main.PROJECT_ROOT / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8")
    overview_template = app_source.split("function Dashboard(", 1)[1].split(
        "\nfunction MetricCard(", 1
    )[0]
    developers_template = app_source.split("function DevelopersDirectory(", 1)[1].split(
        "\nfunction LegacyDeveloperProfile(", 1
    )[0]
    assert "Legacy" not in overview_template
    assert "Legacy" not in developers_template
    assert "Verified JDT recommendation roster" not in developers_template


def test_evaluation_latest_404_when_results_directory_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "EVALUATION_RESULTS_DIR", tmp_path)
    with ASGITestClient(main.app) as client:
        response = client.get("/api/evaluation/latest")
    assert response.status_code == 404
    assert response.json()["detail"] == "No evaluation results saved yet"


def test_evaluation_latest_success_returns_saved_json(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "EVALUATION_RESULTS_DIR", tmp_path)
    saved = {
        "dataset_label": "TEST_DATA",
        "train_bugs": 80,
        "test_bugs": 20,
        "cutoff": "2025-01-01T00:00:00Z",
        "configured_scoring": {"top1": 0.25, "mrr": 0.3333},
        "frequency_baseline": {"top1": 0.20, "mrr": 0.3000},
    }
    (tmp_path / "evaluation.json").write_text(json.dumps(saved), encoding="utf-8")

    with ASGITestClient(main.app) as client:
        response = client.get("/api/evaluation/latest")
    assert response.status_code == 200
    payload = response.json()
    assert payload["test_bugs"] == 20
    assert payload["configured_scoring"]["top1"] == 0.25
    assert "last_updated" in payload


def test_scoring_config_exposes_only_public_scoring_values():
    with ASGITestClient(main.app) as client:
        response = client.get("/api/config/scoring")
    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "weights",
        "hybrid_weights",
        "recency_half_life_days",
        "cold_start_history_threshold",
        "duplicate_cosine_threshold",
    }
    serialized = json.dumps(payload)
    for forbidden in ("db", "database", "path", "secret", "password", "token"):
        assert forbidden not in serialized.lower()


def test_sidebar_template_contains_workspace_and_jdt_items():
    app_source = (main.PROJECT_ROOT / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8")
    expected_items = [
        "Overview",
        "New bug report",
        "Bug history",
        "Developers",
        "Evaluation",
        "Scoring settings",
        "JDT assignment",
        "JDT developers",
    ]
    sidebar_template = app_source.split('<aside className={`sidebar', 1)[1].split("</aside>", 1)[0]
    item_positions = [sidebar_template.index(f'label="{label}"') for label in expected_items]
    assert item_positions == sorted(item_positions)
    assert 'caption="Eclipse JDT ranking"' in sidebar_template


def test_sidebar_template_contains_no_legacy_text():
    app_source = (main.PROJECT_ROOT / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8")
    sidebar_template = app_source.split('<aside className={`sidebar', 1)[1].split("</aside>", 1)[0]
    assert "Legacy" not in sidebar_template
