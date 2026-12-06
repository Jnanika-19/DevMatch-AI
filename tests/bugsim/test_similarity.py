import pandas as pd

from src.bugsim import similarity as similarity_module
from src.bugsim.similarity import SimilarityIndex, exclude_query_bug


def test_similarity_returns_resolved_sorted_shape_and_excludes_query():
    bugs = pd.DataFrame([
        {"bug_id": 1, "title": "login crash on startup", "description": "login crash report",
         "product": "platform", "component": "ui", "status": "RESOLVED", "assignee": "a",
         "resolution": "FIXED", "resolved_at": "2020-01-01T00:00:00Z"},
        {"bug_id": 2, "title": "login crash after update", "description": "login crash report",
         "product": "platform", "component": "ui", "status": "VERIFIED", "assignee": "b",
         "resolution": "FIXED", "resolved_at": "2020-02-01T00:00:00Z"},
        {"bug_id": 3, "title": "login crash still open", "description": "login crash report",
         "product": "platform", "component": "ui", "status": "NEW", "assignee": "c",
         "resolution": None, "resolved_at": None},
    ])
    index = SimilarityIndex().fit(bugs)
    results = index.find("login crash on startup", "login crash report", "platform", "ui", 10)
    assert [item["bug_id"] for item in results] == [1, 2]
    assert all(set(("bug_id", "similarity", "cosine_similarity", "assignee", "resolution", "resolved_at", "component")) <= set(item) for item in results)
    assert all(item["cosine_similarity"] > 0.5 for item in results)
    assert results[0]["similarity"] >= results[1]["similarity"]
    with exclude_query_bug(1):
        without_self = index.find("login crash on startup", "login crash report", "platform", "ui", 10)
    assert all(item["bug_id"] != 1 for item in without_self)
    assert index.find("login crash", "", None, None, 0) == []


def test_similarity_threshold_and_top_three_public_retrieval(monkeypatch):
    bugs = pd.DataFrame([
        {"bug_id": i, "title": f"login issue {i}", "description": "login screen fails",
         "product": "p", "component": "ui", "status": "RESOLVED", "assignee": f"d{i}",
         "resolution": "FIXED", "resolved_at": "2024-01-01T00:00:00Z"}
        for i in range(1, 6)
    ])
    index = SimilarityIndex().fit(bugs)
    monkeypatch.setattr(similarity_module, "_load_index", lambda: index)
    results = index.find("login issue", "login screen fails", "p", "ui", top_k=10,
                         min_cosine_similarity=0.1)
    assert all(row["cosine_similarity"] > 0.1 for row in results)
    assert index.find("login issue", "", "p", "ui", top_k=3,
                      min_cosine_similarity=1.0) == []
    public_results = similarity_module.find_similar(
        "login issue", "login screen fails", "p", "ui", top_k=10,
        min_cosine_similarity=0.1,
    )
    assert len(public_results) <= 3
    assert all(row["cosine_similarity"] > 0.1 for row in public_results)
