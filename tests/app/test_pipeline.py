from src.app import db, pipeline


def test_pipeline_uses_top_three_duplicates_and_live_open_workload(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "pipeline.db")
    db.init_db()
    with db.connect() as connection:
        connection.executemany(
            "INSERT INTO developers(developer_id,name,email) VALUES(?,?,NULL)",
            [("dev-a", "Developer A"), ("dev-b", "Developer B")],
        )
        connection.executemany("""INSERT INTO bugs
            (bug_id,product,component,title,description,created_at,status,assignee)
            VALUES (?, 'p','c','t','d','2025-01-01T00:00:00Z',?,?)""",
            [(1, "NEW", "dev-a"), (2, "ASSIGNED", "dev-a"), (3, "CLOSED", "dev-b")],
        )

    observed = {}

    def fake_similar(_title, _description, _product, _component, top_k):
        observed["similar_top_k"] = top_k
        return []

    def fake_recommend(_bug, _similar, top_k, candidates):
        observed["candidate_ids"] = set(candidates)
        return [
            {"developer_id": "dev-a", "relevance_score": 0.8,
             "feature_evidence": {"total_resolved": 4, "component_resolved_count": 3,
                                  "product_resolved_count": 3, "tfidf_sim": 0.7,
                                  "days_since_last": 0}},
            {"developer_id": "dev-b", "relevance_score": 0.6,
             "feature_evidence": {"total_resolved": 4, "component_resolved_count": 2,
                                  "product_resolved_count": 2, "tfidf_sim": 0.4,
                                  "days_since_last": 180}},
        ]

    monkeypatch.setattr(pipeline, "find_similar", fake_similar)
    monkeypatch.setattr(pipeline, "recommend", fake_recommend)
    result = pipeline.run_pipeline({"product": "p", "component": "c", "title": "T",
                                    "description": "D", "created_at": "2025-02-01T00:00:00Z"})

    by_id = {item["developer_id"]: item for item in result["recommendations"]}
    assert observed == {"similar_top_k": 3, "candidate_ids": {"dev-a", "dev-b"}}
    assert by_id["dev-a"]["feature_evidence"]["open_bug_count"] == 2.0
    assert by_id["dev-b"]["feature_evidence"]["open_bug_count"] == 0.0
    assert by_id["dev-a"]["cold_start"] is False
    assert "not probability" in by_id["dev-a"]["confidence_type"]
    # This is separate display metadata from ranking evidence and exact product/component counts.
    assert by_id["dev-b"]["synthetic_historical_activity"] == {
        "last_activity_at": "2025-01-01T00:00:00Z", "days_since_activity": 31.0
    }
    assert by_id["dev-b"]["recent_activity_history"] == {
        "recent_resolved_bugs": [{
            "bug_id": 3, "title": "t", "product": "p", "component": "c",
            "resolved_at": "2025-01-01T00:00:00Z", "days_since_resolution": 31.0,
        }], "resolved_last_30_days": 0, "resolved_last_90_days": 1, "total_resolved_bugs": 1,
    }
    assert by_id["dev-b"]["feature_evidence"]["component_resolved_count"] == 2


def test_historical_activity_is_unavailable_without_a_valid_report_timestamp():
    assert pipeline._historical_activity_snapshot("dev-a", None) == {
        "last_activity_at": None, "days_since_activity": None,
    }
    assert pipeline._historical_activity_snapshot("dev-a", "not-a-timestamp") == {
        "last_activity_at": None, "days_since_activity": None,
    }


def test_historical_activity_is_unavailable_without_matching_resolved_history(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "empty-history.db")
    db.init_db()
    with db.connect() as connection:
        connection.execute(
            """INSERT INTO bugs (bug_id, product, component, title, description,
               created_at, status, assignee) VALUES (1,'elsewhere','other','t','d',
               '2025-01-01T00:00:00Z','NEW','dev-a')"""
        )
    assert pipeline._historical_activity_snapshot("dev-a", "2025-02-01T00:00:00Z") == {
        "last_activity_at": None, "days_since_activity": None
    }
    assert pipeline._recent_activity_history("dev-a", "2025-02-01T00:00:00Z") == {
        "recent_resolved_bugs": [], "resolved_last_30_days": 0, "resolved_last_90_days": 0,
        "total_resolved_bugs": 0,
    }


def test_component_history_remains_unavailable_when_only_other_components_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "other-component.db")
    db.init_db()
    with db.connect() as connection:
        connection.execute(
            """INSERT INTO developer_component_stats
               (developer_id, product, component, resolved_count, last_activity_at)
               VALUES ('dev-a','platform','runtime',4,'2025-01-01T00:00:00Z')"""
        )
        rows = connection.execute(
            """SELECT resolved_count,last_activity_at FROM developer_component_stats
               WHERE developer_id=? AND product=? AND component=?""",
            ("dev-a", "eclipse", "ui"),
        ).fetchall()
    assert rows == []
