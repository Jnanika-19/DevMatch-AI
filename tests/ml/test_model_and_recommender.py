import numpy as np
import pandas as pd
import pytest

from src.ml.feature_selection import select_features
from src.ml.model import make_test_candidates, ranking_metrics
from src.ml.profiles import build_profiles
from src.ml.recommender import recommend, set_bundle
from tests.ml.test_features import toy_history


class DummyModel:
    classes_ = np.array([0, 1])
    def predict_proba(self, X):
        score = np.clip(X[:, 0] + 0.4, 0.01, 0.99)
        return np.column_stack([1 - score, score])


def test_feature_selection_returns_a_subset():
    rng = np.random.default_rng(42)
    X = rng.random((80, 10)); y = np.asarray([0, 1] * 40); groups = np.repeat(np.arange(40), 2)
    result = select_features(X, y, groups)
    assert 1 <= len(result["indices"]) <= X.shape[1]
    assert set(result["indices"]) <= set(range(X.shape[1]))


def test_metrics_hand_computed_toy_example():
    metrics = ranking_metrics(["a", "b"], [["a", "b"], ["a", "b"]], ks=(1, 2))
    assert metrics["precision@1"] == 0.5
    assert metrics["recall@1"] == 0.5
    assert metrics["mrr"] == 0.75
    assert metrics["map"] == 0.75


def test_test_candidates_exclude_training_bugs_resolved_after_test_boundary():
    history = toy_history()
    history.loc[history["assignee"] == "dev-b@example.org", "resolved_at"] = (
        "2020-02-01T00:00:00Z"
    )
    test = pd.DataFrame([{
        "bug_id": 100, "product": "platform", "component": "ui",
        "severity": "major", "priority": "p1", "title": "login crash in ui",
        "description": "login crash when opening view",
        "created_at": "2020-01-05T00:00:00Z", "status": "RESOLVED",
        "resolved_at": "2020-01-06T00:00:00Z", "assignee": "dev-a@example.org",
    }])

    entries, profiles = make_test_candidates(test, history)

    assert profiles["developer_ids"] == ["dev-a@example.org"]
    assert [developer for developer, _ in entries[0]["candidates"]] == ["dev-a@example.org"]
    assert all(item["assignee"] == "dev-a@example.org" for item in entries[0]["similar"])


def test_recommend_shape_and_ordering():
    profiles = build_profiles(toy_history(), db_path=False)
    set_bundle({"model": DummyModel(), "feature_mask": list(range(10)),
                "profiles": profiles})
    rows = recommend({"product": "platform", "component": "ui", "title": "login crash",
                      "description": "crash in view", "severity": "major", "priority": "p1"}, [], 5)
    set_bundle(None)
    assert len(rows) == 2
    assert all(set(item) == {"developer_id", "relevance_score", "feature_evidence"} for item in rows)
    assert rows[0]["relevance_score"] >= rows[1]["relevance_score"]
    assert all(all(isinstance(value, (int, float)) for value in item["feature_evidence"].values()) for item in rows)


def test_recommender_adds_semantic_scores_without_changing_outer_contract(monkeypatch):
    profiles = build_profiles(toy_history(), db_path=False)
    semantic_a = np.zeros(384, dtype=np.float32); semantic_a[0] = 1.0
    semantic_b = np.zeros(384, dtype=np.float32); semantic_b[1] = 1.0
    profiles["semantic_profiles"] = {
        "dev-a@example.org": semantic_a,
        "dev-b@example.org": semantic_b,
    }
    profiles["semantic_profile_counts"] = {
        "dev-a@example.org": 2, "dev-b@example.org": 2,
    }
    profiles["semantic_profile_as_of"] = None
    profiles["semantic_history_max_event_at"] = "2020-01-04T01:00:00+00:00"
    monkeypatch.setattr("src.ml.recommender.embed_bug", lambda *_args: semantic_a)
    set_bundle({"model": DummyModel(), "feature_mask": list(range(10)),
                "profiles": profiles})
    try:
        rows = recommend({"product": "platform", "component": "ui", "title": "login crash",
                          "description": "crash in view", "severity": "major", "priority": "p1"},
                        [], 5)
    finally:
        set_bundle(None)

    assert all(set(item) == {"developer_id", "relevance_score", "feature_evidence"} for item in rows)
    by_id = {item["developer_id"]: item["feature_evidence"] for item in rows}
    assert by_id["dev-a@example.org"]["semantic_similarity"] == pytest.approx(1.0)
    assert by_id["dev-a@example.org"]["semantic_profile_available"] == 1.0
    assert by_id["dev-b@example.org"]["semantic_similarity"] == pytest.approx(0.0)


def test_recommender_marks_insufficient_semantic_history_unavailable(monkeypatch):
    profiles = build_profiles(toy_history(), db_path=False)
    semantic = np.zeros(384, dtype=np.float32); semantic[0] = 1.0
    profiles["semantic_profiles"] = {
        "dev-a@example.org": semantic,
        "dev-b@example.org": semantic,
    }
    profiles["semantic_profile_counts"] = {
        "dev-a@example.org": 1, "dev-b@example.org": 2,
    }
    profiles["semantic_profile_as_of"] = None
    profiles["semantic_history_max_event_at"] = "2020-01-04T01:00:00+00:00"
    monkeypatch.setattr("src.ml.recommender.embed_bug", lambda *_args: semantic)
    set_bundle({"model": DummyModel(), "feature_mask": list(range(10)),
                "profiles": profiles})
    try:
        rows = recommend({"product": "platform", "component": "ui", "title": "login crash",
                          "description": "crash in view", "severity": "major", "priority": "p1"},
                        [], 5)
    finally:
        set_bundle(None)
    by_id = {item["developer_id"]: item["feature_evidence"] for item in rows}
    assert by_id["dev-a@example.org"]["semantic_similarity"] == 0.0
    assert by_id["dev-a@example.org"]["semantic_profile_available"] == 0.0
    assert by_id["dev-a@example.org"]["semantic_profile_count"] == 1.0


def test_recommender_disables_profiles_that_extend_past_query_time(monkeypatch):
    profiles = build_profiles(toy_history(), db_path=False)
    semantic = np.zeros(384, dtype=np.float32); semantic[0] = 1.0
    profiles["semantic_profiles"] = {
        "dev-a@example.org": semantic, "dev-b@example.org": semantic,
    }
    profiles["semantic_profile_counts"] = {
        "dev-a@example.org": 2, "dev-b@example.org": 2,
    }
    profiles["semantic_profile_as_of"] = None
    profiles["semantic_history_max_event_at"] = "2020-01-04T01:00:00+00:00"
    monkeypatch.setattr(
        "src.ml.recommender.embed_bug",
        lambda *_args: (_ for _ in ()).throw(AssertionError("future profile was used")),
    )
    set_bundle({"model": DummyModel(), "feature_mask": list(range(10)),
                "profiles": profiles})
    try:
        rows = recommend({"product": "platform", "component": "ui", "title": "login crash",
                          "description": "crash in view", "created_at": "2020-01-03T00:00:00Z",
                          "severity": "major", "priority": "p1"}, [], 5)
    finally:
        set_bundle(None)

    assert rows
    assert all("semantic_similarity" not in item["feature_evidence"] for item in rows)
