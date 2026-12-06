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
